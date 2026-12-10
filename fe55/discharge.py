"""Discharge of the input node after a hit: the 'recovery' amplitude estimator and the discharge-current study
(numpy / scipy only).

Recovery estimator (linear ramp). After the charge is collected the node discharges at a constant slope k, so just
after the maximum each pulse is a straight line; extrapolated back to the reference time t_ref it gives the amplitude
without the part already discharged when the maximum is sampled. Standard t_ref = -0.125 us (config): the charge
arrives uniformly within the sampling period before the trigger frame, so this is its mean arrival time:
    V(t) = V_peak - k (t - t_ref)
- ramp of the mean pulse: the mean Kalpha pulse of each run and pixel is fitted with this line on the first n_frames
  frames from t_start (default 0.5, 0.75, 1.0, 1.25 us), keeping only frames still above min_fraction of the maximum
  (the line holds only far from the baseline, so fast discharges keep fewer frames);
- per event: the same frames with the slope fixed to the one of the mean pulse, V_peak = mean of y_i + k (t_i - t_ref).

Discharge study. The node is reset by a current I_eff = m I_reset - I_leak through a transistor that turns off as
the node voltage V (baseline - signal) goes to 0:
    C dV/dt = -I_eff (1 - exp(-V / V_T))
    V(t) = V_T ln[1 + (exp(V_peak / V_T) - 1) exp(-k (t - t_ref) / V_T)],      k = I_eff / C
i.e. the linear ramp for V >> V_T and an exponential tail of time constant V_T / k near the baseline; V_T = kT/q for
an ideal subthreshold transistor (times a slope factor in practice). The mean pulse is fitted with it from fit_start
frames after the maximum until it is back near the baseline (or the end of the acquisition), with V_peak, k and V_T
free; V_T is only constrained by the tail, so it is fixed to thermal_factor * kT/q when the pulse does not get back to
the baseline (or with vt: fixed). k gives I_eff = k C.
"""
import numpy as np
# scipy must be loaded before ROOT: imported after it, its LAPACK calls resolve to ROOT's symbols and fail
# ("Memory error in scipy.linalg.svd"). Every script imports this module before ROOT.
from scipy.optimize import curve_fit

MIN_AMPLITUDE_MV = 8.       # mean pulses below this are not fitted
MIN_DISCHARGE_FRAMES = 5    # frames in the discharge fit
VT_FREE_RANGE = (0.2, 30.)  # limits of a free V_T, in units of the thermal value


def mean_pulse(waveforms, selected, pixel, min_events=20):
    """Mean waveform of pixel over the selected events, its error (standard error, at least 0.02 mV) and the
    number of events; None with fewer than min_events."""
    n = int(np.count_nonzero(selected))
    if n < min_events:
        return None
    w = waveforms[selected, pixel, :].astype(np.float64)
    m = w.mean(0)
    return m, np.maximum(w.std(0, ddof=1) / np.sqrt(n), 0.02), n


# ----------------------------------------------------------------------------------------------
# recovery estimator: linear ramp
# ----------------------------------------------------------------------------------------------
def ramp_frames(t, m, t_start=0.5, n_frames=4, min_fraction=0.5):
    """Frames of the ramp: the first n_frames from t_start on, stopping at the first one below min_fraction of the
    maximum of the mean pulse m. Raises ValueError with fewer than 2 frames."""
    imax = int(np.argmax(m))
    if m[imax] < MIN_AMPLITUDE_MV:
        raise ValueError(f'pulse amplitude {m[imax]:.1f} mV below {MIN_AMPLITUDE_MV:g} mV')
    frames = np.flatnonzero(t >= t_start - 1e-9)[:n_frames]
    low = np.flatnonzero(m[frames] < min_fraction * m[imax])
    if low.size:
        frames = frames[:low[0]]
    if len(frames) < 2:
        raise ValueError(f'fewer than 2 frames above {min_fraction:g} of the maximum from {t_start:g} us')
    return frames


def fit_ramp(t, m, e, frames, t_ref=0.):
    """Weighted straight-line fit V = V_peak - k (t - t_ref) of the mean pulse on frames. Errors scaled by
    sqrt(chi2/ndf) when it is above 1 (3 or more frames). Returns a dict."""
    x, y, w = t[frames] - t_ref, m[frames], 1 / e[frames] ** 2
    sw, sx, sy, sxx, sxy = w.sum(), (w * x).sum(), (w * y).sum(), (w * x * x).sum(), (w * x * y).sum()
    d = sw * sxx - sx ** 2
    a, b = (sxx * sy - sx * sxy) / d, (sw * sxy - sx * sy) / d   # y = a + b x: V_peak = a, k = -b
    cov = np.array([[sxx, sx], [sx, sw]]) / d                     # of (a, b)
    ndf = len(frames) - 2
    chi2 = float(np.sum(w * (y - a - b * x) ** 2))
    if ndf > 0:
        cov = cov * max(1., chi2 / ndf)
    imax = int(np.argmax(m))
    return dict(vpeak=float(a), vpeak_err=float(np.sqrt(cov[0, 0])), k=float(-b), k_err=float(np.sqrt(cov[1, 1])),
                cov_vpeak_k=float(-cov[0, 1]), chi2_ndf=chi2 / ndf if ndf > 0 else np.nan, n_frames=len(frames),
                frames=frames, t_first=float(t[frames[0]]), t_last=float(t[frames[-1]]), t_ref=t_ref,
                amp=float(m[imax]), amp_err=float(e[imax]), t_max=float(t[imax]))


def ramp_events(t, y, k, t_ref=0.):
    """V_peak of each event (rows of y, samples at times t) on its ramp with slope k: mean of y_i + k (t_i - t_ref)."""
    return np.mean(np.asarray(y, np.float64) + k * (t - t_ref), axis=1)


# ----------------------------------------------------------------------------------------------
# discharge study: full discharge curve
# ----------------------------------------------------------------------------------------------
def discharge_curve(t, v_peak, k, v_t, t_ref=0.):
    """V(t) of the discharge model (mV), t in us, k in mV/us. Broadcasts."""
    a = np.maximum(np.asarray(v_peak, float) / v_t, 1e-9)
    u = a + np.log1p(-np.exp(-a)) - k * (np.asarray(t, float) - t_ref) / v_t  # ln(exp(a) - 1) without overflow
    return v_t * np.logaddexp(0., u)


def discharge_window(t, m, fit_start):
    """Frame range [start, stop) of the discharge fit: from fit_start frames after the maximum until the first frame
    back below max(2 mV, 5% of the maximum) included, or the end. Returns (imax, start, stop, back at baseline)."""
    imax = int(np.argmax(m))
    if m[imax] < MIN_AMPLITUDE_MV:
        raise ValueError(f'pulse amplitude {m[imax]:.1f} mV below {MIN_AMPLITUDE_MV:g} mV')
    start = imax + fit_start
    back = np.flatnonzero(m[start:] <= max(2.0, 0.05 * m[imax]))
    stop = start + int(back[0]) + 1 if back.size else len(m)
    if stop - start < MIN_DISCHARGE_FRAMES:
        raise ValueError(f'fewer than {MIN_DISCHARGE_FRAMES} frames in the discharge')
    return imax, start, stop, bool(back.size)


def _curve_fit(t, m, e, p0, free_vt, v_t, t_ref, vt_lo, vt_hi):
    if free_vt:
        f = lambda tt, vp, k, vt: discharge_curve(tt, vp, k, vt, t_ref)
        lo, hi = [0.1, 1e-4, vt_lo], [1e5, 1e4, vt_hi]
        p0 = [*p0, v_t]
    else:
        f = lambda tt, vp, k: discharge_curve(tt, vp, k, v_t, t_ref)
        lo, hi = [0.1, 1e-4], [1e5, 1e4]
    p, cov = curve_fit(f, t, m, p0=p0, sigma=e, absolute_sigma=True, bounds=(lo, hi), method='trf', max_nfev=20000)
    chi2 = float(np.sum(((m - f(t, *p)) / e) ** 2))
    return p, cov, chi2, len(t) - len(p)


def fit_discharge(t, m, e, v_t_thermal, fit_start=2, vt_mode='free', t_ref=0.):
    """Discharge-curve fit of a mean pulse (see the module doc). Returns a dict, raises ValueError if it fails.
    Errors are scaled by sqrt(chi2/ndf) when chi2/ndf > 1."""
    imax, start, stop, back = discharge_window(t, m, fit_start)
    ts, ms, es = t[start:stop], m[start:stop], e[start:stop]
    j = min(2, len(ts) - 1)
    slope = max(0.05, (ms[0] - ms[j]) / (ts[j] - ts[0]))  # mV/us
    p0 = [max(1., ms[0] + slope * (ts[0] - t_ref)), slope]
    note = ''
    free = vt_mode == 'free' and back
    if vt_mode == 'free' and not back:
        note = 'not back at the baseline: V_T fixed to kT/q'
    try:
        p, cov, chi2, ndf = _curve_fit(ts, ms, es, p0, free, v_t_thermal, t_ref,
                                       *(VT_FREE_RANGE[i] * v_t_thermal for i in (0, 1)))
    except (RuntimeError, ValueError) as why:
        if not free:
            raise ValueError(f'fit failed: {why}')
        free, note = False, f'free V_T fit failed ({why}): V_T fixed to kT/q'
        p, cov, chi2, ndf = _curve_fit(ts, ms, es, p0, False, v_t_thermal, t_ref, 0, 0)
    if ndf <= 0 or not np.all(np.isfinite(cov)):
        raise ValueError('no degrees of freedom or undefined covariance')
    cov = cov * max(1., chi2 / ndf)
    err = np.sqrt(np.diag(cov))
    if not (p[1] > 0 and 0 < err[1] < p[1]):
        raise ValueError(f'unresolved slope k = {p[1]:.3g} +- {err[1]:.2g}')
    return dict(vpeak=float(p[0]), vpeak_err=float(err[0]), k=float(p[1]), k_err=float(err[1]),
                v_t=float(p[2]) if free else v_t_thermal, v_t_err=float(err[2]) if free else 0., vt_free=free,
                v_t_thermal=v_t_thermal, cov=cov, chi2_ndf=chi2 / ndf, ndf=ndf, t_ref=t_ref,
                amp=float(m[imax]), amp_err=float(e[imax]), t_max=float(t[imax]),
                i_start=start, i_stop=stop, t_start=float(ts[0]), t_stop=float(ts[-1]), reached_baseline=back, note=note)


def ieff_pa(k, k_err, cap, cap_err):
    """I_eff = k C [pA] for k in mV/us and C in fF, and its error."""
    return k * cap, float(np.hypot(k_err * cap, k * cap_err))
