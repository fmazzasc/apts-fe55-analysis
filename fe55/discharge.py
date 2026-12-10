"""Discharge of the input node after a hit, and the 'recovery' amplitude estimator (numpy / scipy only).

After the charge is collected the node is reset by a constant current I_eff = m I_reset - I_leak through a
transistor that turns off as the node voltage V (baseline - signal) goes to 0:
    C dV/dt = -I_eff (1 - exp(-V / V_T))
whose solution, written with the value V_peak at the reference time t_ref, is
    V(t) = V_T ln[1 + (exp(V_peak / V_T) - 1) exp(-k (t - t_ref) / V_T)],      k = I_eff / C
i.e. a linear discharge at slope k for V >> V_T and an exponential tail of time constant V_T / k near the baseline.
V_T is kT/q for an ideal subthreshold transistor (times a slope factor n in practice).

Prefit: the mean pulse of the Kalpha events of each run and pixel is fitted from fit_start frames after its maximum
until it is back near the baseline (or the end of the acquisition), with V_peak, k and V_T free; V_T is only
constrained by the exponential tail, so it is fixed to thermal_factor * kT/q when the pulse does not get back to the
baseline (or with recovery.vt: fixed).
Per event: the same frames are fitted with V_peak only, k and V_T fixed to the prefit of that pixel (vectorised
Gauss-Newton). V_peak at t_ref = 0 (the trigger frame) is the pulse height without the part discharged before the
maximum is sampled, which grows with k (i.e. with I_reset).
"""
import numpy as np
# scipy must be loaded before ROOT: imported after it, its LAPACK calls resolve to ROOT's symbols and fail
# ("Memory error in scipy.linalg.svd"). Every script imports this module before ROOT.
from scipy.optimize import curve_fit

MIN_AMPLITUDE_MV = 8.   # mean pulses below this are not fitted
MIN_FRAMES = 5          # frames in the recovery fit
VT_FREE_RANGE = (0.2, 30.)  # limits of a free V_T, in units of the thermal value


def _log_expm1(a):
    """ln(exp(a) - 1) for a > 0, without overflow."""
    return a + np.log1p(-np.exp(-a))


def recovery_curve(t, v_peak, k, v_t, t_ref=0.):
    """V(t) of the discharge model (mV), t in us, k in mV/us. Broadcasts."""
    a = np.maximum(np.asarray(v_peak, float) / v_t, 1e-9)
    u = _log_expm1(a) - k * (np.asarray(t, float) - t_ref) / v_t
    return v_t * np.logaddexp(0., u)


def mean_pulse(waveforms, selected, pixel, min_events=20):
    """Mean waveform of pixel over the selected events, its error (standard error, at least 0.02 mV) and the
    number of events; None with fewer than min_events."""
    n = int(np.count_nonzero(selected))
    if n < min_events:
        return None
    w = waveforms[selected, pixel, :].astype(np.float64)
    m = w.mean(0)
    return m, np.maximum(w.std(0, ddof=1) / np.sqrt(n), 0.02), n


def recovery_window(t, m, fit_start):
    """Frame range [start, stop) of the recovery fit: from fit_start frames after the maximum until the first frame
    back below max(2 mV, 5% of the maximum) included, or the end. Returns (imax, start, stop, back at baseline)."""
    imax = int(np.argmax(m))
    if m[imax] < MIN_AMPLITUDE_MV:
        raise ValueError(f'pulse amplitude {m[imax]:.1f} mV below {MIN_AMPLITUDE_MV:g} mV')
    start = imax + fit_start
    back = np.flatnonzero(m[start:] <= max(2.0, 0.05 * m[imax]))
    stop = start + int(back[0]) + 1 if back.size else len(m)
    if stop - start < MIN_FRAMES:
        raise ValueError(f'fewer than {MIN_FRAMES} frames in the recovery')
    return imax, start, stop, bool(back.size)


def _curve_fit(t, m, e, p0, free_vt, v_t, t_ref, vt_lo, vt_hi):
    if free_vt:
        f = lambda tt, vp, k, vt: recovery_curve(tt, vp, k, vt, t_ref)
        lo, hi = [0.1, 1e-4, vt_lo], [1e5, 1e4, vt_hi]
        p0 = [*p0, v_t]
    else:
        f = lambda tt, vp, k: recovery_curve(tt, vp, k, v_t, t_ref)
        lo, hi = [0.1, 1e-4], [1e5, 1e4]
    p, cov = curve_fit(f, t, m, p0=p0, sigma=e, absolute_sigma=True, bounds=(lo, hi), method='trf', max_nfev=20000)
    chi2 = float(np.sum(((m - f(t, *p)) / e) ** 2))
    return p, cov, chi2, len(t) - len(p)


def prefit(t, m, e, v_t_thermal, fit_start=2, vt_mode='free', t_ref=0.):
    """Recovery fit of a mean pulse (see the module doc). Returns a dict, raises ValueError if it fails.
    Errors are scaled by sqrt(chi2/ndf) when chi2/ndf > 1."""
    imax, start, stop, back = recovery_window(t, m, fit_start)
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
    scale = max(1., chi2 / ndf)
    cov = cov * scale
    err = np.sqrt(np.diag(cov))
    if not (p[1] > 0 and 0 < err[1] < p[1]):
        raise ValueError(f'unresolved slope k = {p[1]:.3g} +- {err[1]:.2g}')
    return dict(vpeak=float(p[0]), vpeak_err=float(err[0]), k=float(p[1]), k_err=float(err[1]),
                v_t=float(p[2]) if free else v_t_thermal, v_t_err=float(err[2]) if free else 0., vt_free=free,
                v_t_thermal=v_t_thermal, cov=cov, chi2_ndf=chi2 / ndf, ndf=ndf, t_ref=t_ref,
                amp=float(m[imax]), amp_err=float(e[imax]), t_max=float(t[imax]),
                i_start=start, i_stop=stop, t_start=float(ts[0]), t_stop=float(ts[-1]), reached_baseline=back, note=note)


def fit_events(t, y, k, v_t, t_ref=0., n_iter=30, tol=1e-4):
    """V_peak of each event (rows of y, mV, frames at times t) with k and V_T fixed: least squares by Gauss-Newton,
    vectorised over the events. Returns V_peak, its error (residual RMS / sqrt(sum of the squared derivatives))
    and the convergence flag."""
    y = np.asarray(y, np.float64)
    b = k * (t - t_ref) / v_t
    vp = np.maximum(y[:, 0] + k * (t[0] - t_ref), 1.)  # linear extrapolation of the first frame
    vp_min = 0.05 * v_t
    for _ in range(n_iter):
        a = vp / v_t
        u = _log_expm1(a)[:, None] - b
        model = v_t * np.logaddexp(0., u)
        jac = 1. / (1. + np.exp(-u)) / (-np.expm1(-a))[:, None]  # dV/dV_peak = sigmoid(u) / (1 - exp(-a))
        step = np.sum(jac * (y - model), 1) / np.sum(jac ** 2, 1)
        vp = np.maximum(vp + step, vp_min)
        if np.all(np.abs(step) < tol):
            break
    a = vp / v_t
    u = _log_expm1(a)[:, None] - b
    res = y - v_t * np.logaddexp(0., u)
    jac = 1. / (1. + np.exp(-u)) / (-np.expm1(-a))[:, None]
    err = np.sqrt(np.sum(res ** 2, 1) / max(y.shape[1] - 1, 1) / np.sum(jac ** 2, 1))
    return vp, err, np.abs(step) < 10 * tol


def ieff_pa(k, k_err, cap, cap_err):
    """I_eff = k C [pA] for k in mV/us and C in fF, and its error."""
    return k * cap, float(np.hypot(k_err * cap, k * cap_err))
