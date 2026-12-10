"""Per-run fits of the Fe55 scan, run in worker processes (ROOT is imported in the workers only).

Selections (which signal enters the spectrum of an event):
    seed        largest signal of the matrix, if in the central 2x2 and above threshold (clusterization.py)
    seed_cs1    the same, cluster size 1 only
    pixel_<rc>  signal of one central pixel in every event
Estimators (the amplitude of a pulse):
    maximum     baseline - data at the frame of the matrix-wide maximum (signal_extraction.py)
    recovery    the pulse extrapolated back to t_ref along its discharge ramp, with the slope of the mean Kalpha
                pulse of the pixel (discharge.py). Recovery spectra contain only events above threshold in that
                pixel; events of a pixel whose ramp fit failed get no value (excluded and reported).
"""
import numpy as np

from . import discharge, lineshape
from .common import CENTRAL_PIXELS, pixel_name, thermal_mv
from .config import run_options
from .processing import load_seeds, load_waveforms

WINDOW_MAX_DEV = 0.15  # per-pixel Kalpha fit used for the mean-pulse window only if within 15% of the seed fit


def maximum_values(sel, seeds):
    """Per-event amplitude (maximum estimator) and the per-event baseline and noise of the selection."""
    if sel.startswith('pixel_'):
        r, c = int(sel[6]), int(sel[7])
        return seeds['signal_px'][:, r, c].astype(float), seeds['baseline_px'][:, r, c], float(seeds['noise_px'][r, c])
    v = seeds['seed'].astype(float)
    if sel == 'seed_cs1':
        v = np.where(seeds['cluster_size'] == 1, v, np.nan)
    return v, seeds['baseline_ev'], float(seeds['noise_px'][1:3, 1:3].mean())


def seed_pixel(seeds, events):
    """Index in CENTRAL_PIXELS of the seed of each event, -1 if there is no seed (outside or below threshold)."""
    out = np.full(len(events), -1)
    s, idx = seeds['seed'][events], seeds['seed_index'][events]
    good = np.isfinite(s) & (s > seeds['threshold_mv'])
    for k, (r, c) in enumerate(CENTRAL_PIXELS):
        out[good & (idx[:, 0] == r) & (idx[:, 1] == c)] = k
    return out


def fit_maximum(run, cache, opts):
    """Spectrum and baseline fits of every selection, maximum estimator."""
    ROOT = lineshape.init_root(opts.fit)
    seeds = load_seeds(cache, run)
    fopts = run_options(opts.fit, run)
    out = {}
    for sel in opts.selections:
        values, baseline, noise = maximum_values(sel, seeds)
        spec = lineshape.fit_spectrum(ROOT, f'h_{sel}_{run.stem}', values, fopts, seeds['threshold_mv'])
        bfit = lineshape.fit_baseline(ROOT, f'h_baseline_{sel}_{run.stem}', baseline)
        out[sel] = dict(spectrum=spec, baseline=bfit, noise=noise)
    return out


def kalpha_window(peaks, k):
    """(peak, sigma, source) for the mean pulse of pixel k: its own maximum fit if close to the seed one."""
    seed = next((peaks[s] for s in ('seed', 'seed_cs1') if peaks.get(s)), None)
    px = peaks.get(pixel_name(k))
    if px and (not seed or abs(px[0] / seed[0] - 1) < WINDOW_MAX_DEV):
        return (*px, 'pixel fit')
    if seed:
        return (*seed, 'seed fit')
    return None


def pixel_pulses(run, seeds, wf, opts, peaks):
    """Mean Kalpha pulse of each central pixel of one run, with its ramp (recovery estimator) and its discharge-curve
    fit. peaks: {selection: (Kalpha peak, sigma) of the maximum fit, or None}.
    Returns {pixel index: dict(window, pulse, ramp, discharge, error, discharge_error)}; ramp / discharge are None
    (and error / discharge_error set) when they failed."""
    ro, do = opts.recovery, opts.discharge
    events, waves, t = wf['events'], wf['waveforms'], wf['t_us']
    seed_k = seed_pixel(seeds, events)
    seed_amp = seeds['seed'][events]
    v_t_thermal = do.thermal_factor * thermal_mv(run.temp_meas)
    pixels = {}
    for k in range(len(CENTRAL_PIXELS)):
        px = pixels[k] = dict(window=None, pulse=None, ramp=None, discharge=None, error=None, discharge_error=None)
        w = kalpha_window(peaks, k)
        if not w:
            px['error'] = px['discharge_error'] = 'no Kalpha fit for the window'
            continue
        peak, sigma, src = w
        lo, hi = peak - ro.window[0] * sigma, peak + ro.window[1] * sigma
        px['window'] = (lo, hi, src)
        mp = discharge.mean_pulse(waves, (seed_k == k) & (seed_amp >= lo) & (seed_amp <= hi), k, ro.min_events)
        if not mp:
            px['error'] = px['discharge_error'] = 'too few Kalpha events'
            continue
        m, e, n = mp
        px['pulse'] = dict(t=t, m=m, e=e, n=n)
        try:
            frames = discharge.ramp_frames(t, m, ro.t_start_us, ro.n_frames, ro.min_fraction)
            px['ramp'] = discharge.fit_ramp(t, m, e, frames, ro.t_ref_us)
        except ValueError as why:
            px['error'] = str(why)
        try:
            px['discharge'] = discharge.fit_discharge(t, m, e, v_t_thermal, do.fit_start, do.vt, ro.t_ref_us)
        except ValueError as why:
            px['discharge_error'] = str(why)
    return pixels


def fit_recovery(run, cache, opts, peaks):
    """Mean pulses of the four central pixels, per-event V_peak on the ramp of the pixel and the recovery spectra of
    every selection. peaks: {run key: {selection: (Kalpha peak, sigma) of the maximum fit, or None}}."""
    seeds = load_seeds(cache, run)
    wf = load_waveforms(cache, run)
    events, waves, t = wf['events'], wf['waveforms'], wf['t_us']
    pixels = pixel_pulses(run, seeds, wf, opts, peaks[run.key])
    seed_k = seed_pixel(seeds, events)
    vp = np.full((len(CENTRAL_PIXELS), len(events)), np.nan)  # per-event V_peak, waveform-cache order
    for k, px in pixels.items():
        ramp = px['ramp']
        if ramp:  # events used by a selection: seed in this pixel or this pixel above threshold
            r, c = CENTRAL_PIXELS[k]
            use = np.flatnonzero((seed_k == k) | (seeds['signal_px'][events, r, c] > seeds['threshold_mv']))
            fr = ramp['frames']
            vp[k, use] = discharge.ramp_events(t[fr], waves[use][:, k, fr], ramp['k'], ramp['t_ref'])

    # Kalpha starting value of the recovery spectra: V_peak of the ramp of the mean Kalpha pulse. The tallest bump is
    # not safe: at large k the ramp moves the low-amplitude background (events already back at the baseline) up by
    # k (t - t_ref) too, where it can outnumber the Kalpha
    expected = {k: px['ramp']['vpeak'] for k, px in pixels.items() if px['ramp']}
    n_ev = len(seeds['seed'])
    spectra, excluded = {}, {}
    ROOT = lineshape.init_root(opts.fit)
    fopts = run_options(opts.fit, run)
    for sel in opts.selections:
        values = np.full(n_ev, np.nan)
        if sel.startswith('pixel_'):
            k = [pixel_name(i) for i in range(len(CENTRAL_PIXELS))].index(sel)
            r, c = CENTRAL_PIXELS[k]
            want = seeds['signal_px'][events, r, c] > seeds['threshold_mv']
            values[events[want]] = vp[k, want]
        else:
            want = seed_k >= 0
            if sel == 'seed_cs1':
                want &= seeds['cluster_size'][events] == 1
            values[events[want]] = vp[seed_k[want], np.flatnonzero(want)]
        excluded[sel] = int(np.count_nonzero(want)) - int(np.isfinite(values).sum())
        if sel.startswith('pixel_'):
            guess = expected.get(k)
        else:  # seed: the pixels weighted by their seed events
            ws = [(v, np.count_nonzero(seed_k[want] == i)) for i, v in expected.items()]
            guess = sum(v * n for v, n in ws) / sum(n for _, n in ws) if sum(n for _, n in ws) else None
        spectra[sel] = lineshape.fit_spectrum(ROOT, f'h_rec_{sel}_{run.stem}', values, fopts, seeds['threshold_mv'],
                                              guess)
    return dict(pixels=pixels, spectra=spectra, excluded=excluded)
