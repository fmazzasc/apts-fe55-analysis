#!/usr/bin/env python3
"""
Discharge of the mean Fe55 Kalpha pulse of each run and central pixel, standalone: quick studies of the recovery
prefit with options different from the config, without refitting the spectra.

    python fe55_pulse_scan.py fe55_configs/<chip>.yaml [--t_ref 0] [--vt free|fixed] [--fit_start 2] ...

Needs the waveform cache and the output of fe55_scan.py (Kalpha windows from its tables/peaks_<sel>_maximum).
For each run and pixel (fe55/pipeline.py prefit_pixels, model in fe55/discharge.py):
    mean pulse    average waveform of the events with the seed in that pixel and seed amplitude within
                  [peak - lo sigma, peak + hi sigma] of the Kalpha maximum fit of that pixel (else of the seed)
    recovery fit  V(t) = V_T ln[1 + (exp(V_peak / V_T) - 1) exp(-k (t - t_ref) / V_T)],   k = I_eff / C
    I_eff         k C, C = 1640 e / amplitude (--capacitance: V_peak of the mean pulse of each run, or the
                  maximum-estimator Kalpha peak at the lowest I_reset of each pixel and VBB)
    I_eff vs I_reset at fixed T fitted with I_eff = m I_reset - I_leak.

Output: results/fe55_scan/<chip>/fe55_pulses_<chip>[_<tag>].root
    discharge/...                       as in fe55_scan.py (recovery fits, mean pulses, k, V_T, I_eff, I_leak)
    amplitude/VBB<v>/c_amp_vs_ireset_T<t>, c_amp_vs_temperature_Ireset<i>
                                        V_peak(t_ref) of the mean pulse (full markers) and its maximum (open) per pixel
"""
import argparse
from argparse import Namespace
from collections import defaultdict

import numpy as np

from fe55 import output
from fe55.common import CENTRAL_PIXELS, capacitance_ff, num, pixel_name
from fe55.config import load_config, output_file
from fe55.discharge import ieff_pa
from fe55.pipeline import prefit_pixels
from fe55.plots import PIXEL_COLORS, PIXEL_MARKERS, linear_fit, make_graph, setup_root, slice_canvas, style_graph
from fe55.processing import load_seeds, load_waveforms, waveform_path
from fe55.runs import find_runs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', help='YAML config of the chip (fe55_configs/)')
    p.add_argument('--window', type=float, nargs=2, metavar=('LO', 'HI'), help='Kalpha window [sigma] (config: recovery.window)')
    p.add_argument('--fit_start', type=int, help='first fitted frame after the maximum (config: recovery.fit_start)')
    p.add_argument('--vt', choices=('free', 'fixed'), help='V_T free or fixed to kT/q (config: recovery.vt)')
    p.add_argument('--thermal_factor', type=float, help='fixed V_T = factor * kT/q (config: recovery.thermal_factor)')
    p.add_argument('--t_ref', type=float, help='time [us] at which V_peak is evaluated (config: recovery.t_ref_us)')
    p.add_argument('--capacitance', choices=('vpeak', 'maximum'), default='vpeak',
                   help='C from V_peak of the mean pulse of each run (default) or from the maximum Kalpha peak at the '
                        'lowest I_reset of each pixel and VBB (the least discharged sample)')
    p.add_argument('--tag', default='', help='suffix of the output file')
    return p.parse_args()


def read_peaks(ROOT, path, selections):
    """{run key: {selection: (peak, sigma) or None}} from the tables/peaks_<sel>_maximum trees of fe55_scan.py."""
    f = ROOT.TFile.Open(str(path))
    if not f or f.IsZombie():
        raise SystemExit(f'{path}: run fe55_scan.py first')
    peaks = defaultdict(dict)
    for sel in selections:
        t = f.Get(f'tables/peaks_{sel}_maximum')
        if not t:
            continue
        for e in t:
            ok = e.ok > 0 and np.isfinite(e.peak)
            peaks[(e.vbb, e.ireset, e.temp_set)][sel] = (e.peak, e.sigma) if ok else None
    f.Close()
    return peaks


def amplitude_canvases(w, prefits, runs_by_key, t_ref):
    """V_peak(t_ref) of the mean pulse and its maximum vs I_reset (with linear fits) and vs T, per pixel."""
    R = w.ROOT
    lab_v = f'V_{{peak}}(t_{{ref}} = {t_ref:g} #mus)'
    for vbb in sorted({k[0] for k in prefits}):
        good = {k: p['prefit'] for k, p in prefits.items() if k[0] == vbb and p['prefit']}
        print(f'\nVBB {vbb:g} V: mean-pulse amplitude slope vs I_reset [mV/uA], maximum -> V_peak(t_ref = {t_ref:g} us)')
        for kind, groups in (('ireset', sorted({k[2] for k in good})), ('temperature', sorted({k[1] for k in good}))):
            for fixed in groups:
                graphs = []
                for k, (r, c) in enumerate(CENTRAL_PIXELS):
                    pts = sorted((key[1] if kind == 'ireset' else runs_by_key[key[:3]].temp_meas, pf) for key, pf in good.items()
                                 if key[3] == k and (key[2] if kind == 'ireset' else key[1]) == fixed)
                    if len(pts) < 2:
                        continue
                    x = [p[0] for p in pts]
                    gv = make_graph(R, f'g_vpeak_{kind}_{num(fixed)}_px{r}{c}', '', x, [p[1]['vpeak'] for p in pts],
                                    [p[1]['vpeak_err'] for p in pts])
                    gm = make_graph(R, f'g_max_{kind}_{num(fixed)}_px{r}{c}', '', x, [p[1]['amp'] for p in pts],
                                    [p[1]['amp_err'] for p in pts])
                    style_graph(gv, PIXEL_COLORS[k], PIXEL_MARKERS[k])
                    style_graph(gm, PIXEL_COLORS[k], PIXEL_MARKERS[k] + 4)
                    lv = linear_fit(R, gv, PIXEL_COLORS[k])
                    lm = linear_fit(R, gm, PIXEL_COLORS[k], 2) if kind == 'ireset' else None
                    graphs += [(gv, lv, f'pixel ({r},{c}), {lab_v}'), (gm, lm, f'pixel ({r},{c}), maximum')]
                    if lv and lm:
                        print(f"  T {fixed:>4g}, pixel ({r},{c}): {lm['slope']:+7.2f} +- {lm['slope_err']:4.2f} -> "
                              f"{lv['slope']:+7.2f} +- {lv['slope_err']:4.2f} ({len(pts)} currents)")
                if not graphs:
                    continue
                if kind == 'ireset':
                    name, sub, xt, unit = f'c_amp_vs_ireset_T{num(fixed)}', f'T_{{set}} = {fixed:g} #circC', 'I_{reset} [#muA]', 'mV/#muA'
                else:
                    name, sub, xt, unit = (f'c_amp_vs_temperature_Ireset{num(fixed)}', f'I_{{reset}} = {fixed:g} #muA',
                                           'T_{meas} [#circC]', 'mV/#circC')
                w.put(f'amplitude/VBB{vbb:g}', slice_canvas(R, name, f'{w.tag}, V_{{BB}} = {vbb:g} V, {sub}', graphs, xt, unit,
                                                            w.keep, ytitle='Mean K#alpha pulse amplitude [mV]'), name)


def main():
    args = parse_args()
    cfg, opts = load_config(args.config)
    ro = opts.recovery
    for key, val in (('window', args.window), ('fit_start', args.fit_start), ('vt', args.vt),
                     ('thermal_factor', args.thermal_factor), ('t_ref_us', args.t_ref)):
        if val is not None:
            setattr(ro, key, val)
    runs = [r for r in find_runs(opts.chip_dir, opts.vbb, set(opts.exclude)) if waveform_path(opts.cache, r).is_file()]
    if not runs:
        raise SystemExit('no run with cached waveforms: run fe55_scan.py first')
    chip = runs[0].chip
    runs_by_key = {r.key: r for r in runs}
    ROOT = setup_root()
    peaks = read_peaks(ROOT, output_file(opts, chip), ['seed', 'seed_cs1', *(pixel_name(k) for k in range(4))])

    prefits = {}
    for run in runs:
        px = prefit_pixels(run, load_seeds(opts.cache, run), load_waveforms(opts.cache, run), ro, peaks.get(run.key, {}))
        for k, p in px.items():
            prefits[(*run.key, k)] = p
            if p['error']:
                print(f'VBB {run.vbb:g}, Ireset {run.ireset:g}, T {run.temp_set:g}, pixel {CENTRAL_PIXELS[k]}: {p["error"]}')

    # capacitance and I_eff
    lowest = {}
    if args.capacitance == 'maximum':
        for (vbb, ir, ts, k) in prefits:
            pk = peaks.get((vbb, ir, ts), {}).get(pixel_name(k)) or peaks.get((vbb, ir, ts), {}).get('seed')
            if pk and ir < lowest.get((vbb, k), (np.inf,))[0]:
                lowest[(vbb, k)] = (ir, pk[0])
    for key, p in prefits.items():
        p.update(cap=np.nan, cap_err=np.nan, cap_src='', ieff=np.nan, ieff_err=np.nan)
        pf = p['prefit']
        if not pf:
            continue
        if args.capacitance == 'maximum' and (key[0], key[3]) in lowest:
            ir, amp = lowest[(key[0], key[3])]
            p['cap'], p['cap_err'] = capacitance_ff(amp, 0.02 * amp)
            p['cap_src'] = f'maximum at {ir:g} #muA'
        else:
            p['cap'], p['cap_err'] = capacitance_ff(pf['vpeak'], pf['vpeak_err'])
            p['cap_src'] = 'mean-pulse V_{peak}'
        p['ieff'], p['ieff_err'] = ieff_pa(pf['k'], pf['k_err'], p['cap'], p['cap_err'])

    tag = f'_{args.tag}' if args.tag else ''
    out_path = output_file(opts, chip).parent / f'fe55_pulses_{chip}{tag}.root'
    fout = ROOT.TFile(str(out_path), 'RECREATE')
    w = output.Writer(ROOT, fout, chip, opts.fluence)
    w.put('info', ROOT.TObjString(str(vars(Namespace(**vars(ro))))), 'recovery_options')
    output.write_discharge(w, prefits, runs_by_key)
    output.write_tree(w, 'tables', 'prefits', output.prefit_rows(prefits, runs_by_key), output.PREFIT_FIELDS)
    amplitude_canvases(w, prefits, runs_by_key, ro.t_ref_us)
    fout.Close()
    print(f'\nOutput: {out_path}')


if __name__ == '__main__':
    main()
