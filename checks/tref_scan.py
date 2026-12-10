#!/usr/bin/env python3
"""
Check of the reference time of the recovery estimator: where do the discharge ramps of the different I_reset cross?

In the linear part of the discharge (V >> V_T) the mean Kalpha pulse of run i is a ramp
    V_i(t) = A_i - k_i (t - t_ref0)
with A_i = V_peak and k_i = I_eff / C from the prefit of fe55_scan.py (t_ref0 = recovery.t_ref_us, normally 0).
If the I_reset dependence of the maximum is only the charge discharged before the sampling, the ramps of one pixel,
VBB and temperature all start from the same amplitude P at the arrival time t*, i.e. they cross in one point:
    A_i = P + k_i (t* - t_ref0)
so a straight-line fit of A_i vs k_i gives t* - t_ref0 (slope) and P (intercept); the chi2/ndf (3 or more currents)
tests whether there is a common crossing. Errors: sigma_i^2 = sigma_A^2 + (t*-t_ref0)^2 sigma_k^2
- 2 (t*-t_ref0) cov(A, k), iterated. The intersections of each pair of ramps are printed as well.
t* should be the same for all pixels, temperatures, VBB and chips.

Cross-check (column t*_peak): the same zero of the I_reset slope from the recovery Kalpha peaks P0 of the per-event
spectra, moved along the discharge curve of each run, P(t_ref) = V_T ln[1 + (exp(P0/V_T) - 1) exp(-k (t_ref - t_ref0)/V_T)].

Input: the outputs of fe55_scan.py run with recovery and the pixel selections (tables/prefits,
tables/peaks_pixel_<rc>_recovery). Default: every results/fe55_scan/<chip>/fe55_<chip>.root.
Output: results/fe55_scan/checks/tref_scan.root
    <chip>/VBB<v>/pixel_<rc>/c_ramps_T<t>   linear ramps of each I_reset with the mean-pulse samples, and t*
    <chip>/VBB<v>/c_A_vs_k_T<t>            V_peak vs k with the line fits (slope = t*), per pixel
    <chip>/VBB<v>/c_tstar_vs_T             t* vs measured temperature per pixel (full: ramps, open: peaks)
    <chip>/c_tstar_vs_vbb_T<t>             t* (ramps) vs VBB, per pixel
    comparison/c_tstar_vs_T_VBB<v>         t* (ramps) averaged over the pixels, per chip
    comparison/c_tstar_vs_vbb              t* (ramps) averaged over pixels and temperatures, per chip
"""
import argparse
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe55.common import CENTRAL_PIXELS, RESULTS_DIR, chip_title, num  # noqa: E402
from fe55.discharge import recovery_curve  # noqa: E402
from fe55.plots import (COLORS, PALETTE, PIXEL_COLORS, PIXEL_MARKERS, make_graph, mkdir, setup_root,  # noqa: E402
                        slice_canvas, style_graph)

T_GRID = np.linspace(-1.5, 1.5, 601)  # us, for the cross-check


def read_tree(f, name):
    t = f.Get(name)
    if not t:
        return []
    names = [b.GetName() for b in t.GetListOfBranches()]
    return [{n: getattr(e, n) for n in names} for e in t]


def weighted_line(x, y, e):
    """Intercept, slope, their errors and chi2 of the weighted least-squares line y = a + b x."""
    w = 1 / e ** 2
    sw, sx, sy, sxx, sxy = w.sum(), (w * x).sum(), (w * y).sum(), (w * x * x).sum(), (w * x * y).sum()
    d = sw * sxx - sx ** 2
    a, b = (sxx * sy - sx * sxy) / d, (sw * sxy - sx * sy) / d
    return a, b, np.sqrt(sxx / d), np.sqrt(sw / d), float(np.sum(((y - a - b * x) / e) ** 2))


def ramp_crossing(ramps, n_iter=10):
    """ramps: dicts with A, A_err, k, k_err, cov, t_ref0. Line fit A = P + k dt with dt = t* - t_ref0."""
    A, eA, k, ek, cov = (np.array([r[f] for r in ramps], float) for f in ('A', 'A_err', 'k', 'k_err', 'cov'))
    t0 = ramps[0]['t_ref0']
    dt = 0.
    for _ in range(n_iter):
        e = np.sqrt(np.maximum(eA ** 2 + dt ** 2 * ek ** 2 - 2 * dt * cov, 1e-12))
        P, dt, P_err, dt_err, chi2 = weighted_line(k, A, e)
    pairs = [(ri['ireset'], rj['ireset'], t0 + (ri['A'] - rj['A']) / (ri['k'] - rj['k']))
             for ri, rj in itertools.combinations(ramps, 2) if ri['k'] != rj['k']]
    n = len(ramps)
    return dict(t=t0 + dt, t_err=dt_err, P=P, P_err=P_err, chi2_ndf=chi2 / (n - 2) if n > 2 else np.nan, pairs=pairs, n=n)


def peak_crossing(points):
    """Cross-check: zero of the I_reset slope of the recovery peaks moved along the discharge curves.
    points: dicts with ireset, P0, P0_err, k, v_t, t_ref0."""
    ir, p0, e0, k, vt, t0 = (np.array([p[f] for p in points], float) for f in ('ireset', 'P0', 'P0_err', 'k', 'v_t', 't_ref0'))
    a = p0 / vt
    slopes, errs = [], []
    for t in T_GRID:
        u = a + np.log1p(-np.exp(-a)) - k * (t - t0) / vt
        e = e0 / (1 + np.exp(-u)) / (-np.expm1(-a))  # dP/dP0
        _, s, _, se, _ = weighted_line(ir, recovery_curve(t, p0, k, vt, t0), e)
        slopes.append(s)
        errs.append(se)
    slopes = np.array(slopes)
    cross = np.flatnonzero(np.sign(slopes[:-1]) != np.sign(slopes[1:]))
    if not cross.size:
        return np.nan, np.nan
    i = cross[0]
    f = slopes[i] / (slopes[i] - slopes[i + 1])
    ds = (slopes[i + 1] - slopes[i]) / (T_GRID[i + 1] - T_GRID[i])
    return float(T_GRID[i] + f * (T_GRID[i + 1] - T_GRID[i])), float(errs[i] / abs(ds))


def wmean(vals):
    v = np.array([x for x in vals if np.isfinite(x[0]) and x[1] > 0])
    if not len(v):
        return np.nan, np.nan
    w = 1 / v[:, 1] ** 2
    return float(np.sum(w * v[:, 0]) / w.sum()), float(1 / np.sqrt(w.sum()))


def read_pulse(f, vbb, r, c, ireset, temp_set):
    """(t, mean pulse, error) of a run and pixel from its recovery-fit canvas in the fe55_scan.py output, or None."""
    name = f'pulse_Ireset{num(ireset)}_T{num(temp_set)}'
    canvas = f.Get(f'discharge/VBB{vbb:g}/pixel_{r}{c}/recovery_fits/{name}')
    g = canvas.GetListOfPrimitives().FindObject(f'g_{name}') if canvas else None
    if not g:
        return None
    n = g.GetN()
    return tuple(np.array([get(i) for i in range(n)]) for get in (g.GetPointX, g.GetPointY, g.GetErrorY))


def ramps_canvas(ROOT, name, title, ramps, res, keep, t_max):
    """Linear ramps A_i - k_i (t - t_ref0) of each I_reset with the mean-pulse samples (full markers: frames of the
    prefit, open: the others), and the fitted crossing (P at t*)."""
    t = np.linspace(-0.75, t_max, 60)
    graphs, points = [], []
    for i, r in enumerate(ramps):
        col = PALETTE[(i + 1) % len(PALETTE)]
        g = ROOT.TGraph(len(t), t, r['A'] - r['k'] * (t - r['t_ref0']))
        g.SetLineColor(col)
        g.SetLineWidth(2)
        graphs.append((g, None, f"I_{{reset}} = {r['ireset']:g} #muA: k = {r['k']:.2f} mV/#mus"))
        if r['pulse'] is None:
            continue
        tp, mp, ep = r['pulse']
        inside = (tp >= t[0]) & (tp <= t_max)
        fitted = (tp >= r['t_start'] - 1e-6) & (tp <= r['t_stop'] + 1e-6)
        for sel, marker in ((inside & fitted, 20), (inside & ~fitted, 24)):
            if sel.any():
                gp = make_graph(ROOT, f'g_pulse_{name}_{i}_{marker}', '', tp[sel], mp[sel], ep[sel])
                style_graph(gp, col, marker)
                gp.SetMarkerSize(0.8)
                points.append(gp)
    gx = make_graph(ROOT, f'g_cross_{name}', '', [res['t']], [res['P']], [res['P_err']])
    gx.SetPointError(0, res['t_err'], res['P_err'])
    style_graph(gx, ROOT.kBlack, 29)
    gx.SetMarkerSize(1.8)
    graphs.append((gx, None, f"t* = {res['t']:.3f} #pm {res['t_err']:.3f} #mus, P = {res['P']:.1f} mV, "
                             f"#chi^{{2}}/ndf = {res['chi2_ndf']:.2f}"))
    c = slice_canvas(ROOT, name, title, graphs, 'Time from trigger [#mus]', None, keep,
                     ytitle='Mean K#alpha pulse and linear ramps [mV]', draw='L')
    for gp in points:
        gp.Draw('P same')
    gx.Draw('P same')  # the crossing on top
    note = ROOT.TLatex(0.13, 0.13, 'mean pulse: #bullet fitted frames (prefit), #circ other frames')
    note.SetNDC()
    note.SetTextSize(0.028)
    note.Draw()
    keep += points + [note]
    return c


def analyse_chip(ROOT, path, fout, keep, t_max):
    f = ROOT.TFile.Open(str(path))
    chip = path.stem.removeprefix('fe55_')
    fl = f.Get('info/fluence')
    tag = chip_title(chip, fl.GetVal() if fl else None)
    prefits = read_tree(f, 'tables/prefits')
    if not prefits:
        print(f'{path}: no tables/prefits (run fe55_scan.py with recovery), skipped')
        f.Close()
        return []
    if 'cov_vpeak_k' not in prefits[0]:
        print(f'{path}: tables/prefits without cov_vpeak_k (older output): V_peak-k correlation neglected')
    peaks = {}
    for r, c in CENTRAL_PIXELS:
        for row in read_tree(f, f'tables/peaks_pixel_{r}{c}_recovery'):
            if row['ok']:
                peaks[(row['vbb'], row['ireset'], row['temp_set'], r, c)] = row
    groups = defaultdict(list)  # (vbb, temp_set, row, col) -> ramps
    for p in prefits:
        r, c = int(p['row']), int(p['col'])
        pk = peaks.get((p['vbb'], p['ireset'], p['temp_set'], r, c))
        groups[(p['vbb'], p['temp_set'], r, c)].append(dict(
            ireset=p['ireset'], temp_meas=p['temp_meas'], A=p['vpeak'], A_err=p['vpeak_err'], k=p['k'], k_err=p['k_err'],
            cov=p.get('cov_vpeak_k', 0.), v_t=p['v_t'], t_ref0=p['t_ref'], t_start=p['t_start'], t_stop=p['t_stop'],
            pulse=read_pulse(f, p['vbb'], r, c, p['ireset'], p['temp_set']),
            P0=pk['peak'] if pk else np.nan, P0_err=pk['peak_err'] if pk else np.nan))

    results = []
    print(f'\n{tag}\n{"VBB":>5} {"Tset":>5} {"pixel":>6} {"N":>2} {"t* ramps [us]":>16} {"chi2/ndf":>8} {"P [mV]":>7} '
          f'{"t* peaks [us]":>16}  pairwise crossings [us]')
    d = mkdir(fout, chip)
    for key in sorted(groups):
        ramps = sorted(groups[key], key=lambda r: r['ireset'])
        if len(ramps) < 2:
            continue
        vbb, ts, r, c = key
        res = ramp_crossing(ramps)
        with_peak = [x for x in ramps if np.isfinite(x['P0'])]
        res['t_peak'], res['t_peak_err'] = peak_crossing(with_peak) if len(with_peak) >= 2 else (np.nan, np.nan)
        res.update(chip=chip, vbb=vbb, temp_set=ts, temp_meas=float(np.mean([x['temp_meas'] for x in ramps])), row=r, col=c)
        results.append(res)
        pairs = ', '.join(f'{a:g}/{b:g}: {t:+.2f}' for a, b, t in res['pairs'])
        print(f"{vbb:>5g} {ts:>5g} {f'({r},{c})':>6} {res['n']:>2} {res['t']:>+8.3f} +- {res['t_err']:<5.3f} "
              f"{res['chi2_ndf']:>8.2f} {res['P']:>7.1f} {res['t_peak']:>+8.3f} +- {res['t_peak_err']:<5.3f}  {pairs}")
        title = f'{tag}, V_{{BB}} = {vbb:g} V, pixel ({r},{c}), T_{{set}} = {ts:g} #circC'
        mkdir(d, f'VBB{vbb:g}/pixel_{r}{c}').WriteTObject(
            ramps_canvas(ROOT, f'c_ramps_T{num(ts)}', title, ramps, res, keep, t_max), f'c_ramps_T{num(ts)}')
        res['ramps'] = ramps
    f.Close()

    for vbb in sorted({x['vbb'] for x in results}):
        rv = [x for x in results if x['vbb'] == vbb]
        vdir = mkdir(d, f'VBB{vbb:g}')
        for ts in sorted({x['temp_set'] for x in rv}):
            graphs = []
            for k, (r, c) in enumerate(CENTRAL_PIXELS):
                for res in (x for x in rv if x['temp_set'] == ts and (x['row'], x['col']) == (r, c)):
                    rr = res['ramps']
                    g = ROOT.TGraphErrors(len(rr), np.array([x['k'] for x in rr]), np.array([x['A'] for x in rr]),
                                          np.array([x['k_err'] for x in rr]), np.array([x['A_err'] for x in rr]))
                    style_graph(g, PIXEL_COLORS[k], PIXEL_MARKERS[k])
                    ks = [x['k'] for x in rr]
                    line = ROOT.TF1(f'line_{chip}_{num(vbb)}_{num(ts)}_{r}{c}', 'pol1', min(ks), max(ks))
                    line.SetParameters(res['P'], res['t'] - rr[0]['t_ref0'])
                    line.SetLineColor(PIXEL_COLORS[k])
                    g.GetListOfFunctions().Add(line)
                    keep.append(line)
                    graphs.append((g, None, f"pixel ({r},{c}): t* = {res['t']:.3f} #pm {res['t_err']:.3f} #mus, "
                                            f"#chi^{{2}}/ndf = {res['chi2_ndf']:.2f}"))
            if graphs:
                vdir.WriteTObject(slice_canvas(ROOT, f'c_A_vs_k_T{num(ts)}', f'{tag}, V_{{BB}} = {vbb:g} V, T_{{set}} = {ts:g} #circC',
                                               graphs, 'k = I_{eff}/C [mV/#mus]', None, keep,
                                               ytitle='V_{peak}(t_{ref}) of the mean pulse [mV]'), f'c_A_vs_k_T{num(ts)}')
        graphs = []
        for k, (r, c) in enumerate(CENTRAL_PIXELS):
            px = sorted((x for x in rv if (x['row'], x['col']) == (r, c)), key=lambda x: x['temp_meas'])
            for field, marker, lab in (('t', PIXEL_MARKERS[k], 'ramps'), ('t_peak', PIXEL_MARKERS[k] + 4, 'peaks')):
                pts = [(x['temp_meas'], x[field], x[field + '_err']) for x in px if np.isfinite(x[field])]
                if pts:
                    g = make_graph(ROOT, f'g_tstar_{field}_{num(vbb)}_{r}{c}', '', *zip(*pts))
                    style_graph(g, PIXEL_COLORS[k], marker)
                    graphs.append((g, None, f'pixel ({r},{c}), {lab}'))
        if graphs:
            vdir.WriteTObject(slice_canvas(ROOT, 'c_tstar_vs_T', f'{tag}, V_{{BB}} = {vbb:g} V', graphs, 'T_{meas} [#circC]',
                                           None, keep, ytitle='t* [#mus]', draw='PL'), 'c_tstar_vs_T')
    for ts in sorted({x['temp_set'] for x in results}):
        graphs = []
        for k, (r, c) in enumerate(CENTRAL_PIXELS):
            pts = sorted((x['vbb'], x['t'], x['t_err']) for x in results if x['temp_set'] == ts and (x['row'], x['col']) == (r, c))
            if len(pts) >= 2:
                g = make_graph(ROOT, f'g_tstar_vbb_{num(ts)}_{r}{c}', '', *zip(*pts))
                style_graph(g, PIXEL_COLORS[k], PIXEL_MARKERS[k])
                graphs.append((g, None, f'pixel ({r},{c})'))
        if graphs:
            d.WriteTObject(slice_canvas(ROOT, f'c_tstar_vs_vbb_T{num(ts)}', f'{tag}, T_{{set}} = {ts:g} #circC', graphs,
                                        'V_{BB} [V]', None, keep, ytitle='t* (ramps) [#mus]', draw='PL'), f'c_tstar_vs_vbb_T{num(ts)}')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='*', type=Path, help='fe55_<chip>.root files (default: all in results/fe55_scan)')
    p.add_argument('-o', '--output', type=Path, default=RESULTS_DIR / 'checks' / 'tref_scan.root')
    p.add_argument('--t_max', type=float, default=2.,
                   help='end of the time axis of the ramp canvases [us] (default %(default)s)')
    args = p.parse_args()
    files = args.files or sorted(RESULTS_DIR.glob('*/fe55_*.root'))
    ROOT = setup_root()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fout = ROOT.TFile(str(args.output), 'RECREATE')
    keep, results = [], []
    for path in files:
        results += analyse_chip(ROOT, path, fout, keep, args.t_max)

    chips = sorted({x['chip'] for x in results})
    d = mkdir(fout, 'comparison')
    print('\nt* (ramps) averaged over pixels and temperatures [us]   (cross-check from the peaks)')
    vs_vbb = []
    for i, chip in enumerate(chips):
        rc = [x for x in results if x['chip'] == chip]
        pts = []
        for vbb in sorted({x['vbb'] for x in rc}):
            m, e = wmean([(x['t'], x['t_err']) for x in rc if x['vbb'] == vbb])
            mp, ep = wmean([(x['t_peak'], x['t_peak_err']) for x in rc if x['vbb'] == vbb])
            if np.isfinite(m):
                pts.append((vbb, m, e))
                print(f'  {chip:<18} VBB {vbb:>4g}: {m:+.3f} +- {e:.3f}   ({mp:+.3f} +- {ep:.3f})')
        if pts:
            g = make_graph(ROOT, f'g_tstar_vbb_{chip}', '', *zip(*pts))
            style_graph(g, COLORS[i % len(COLORS)], 20 + i)
            vs_vbb.append((g, None, chip))
    if vs_vbb:
        d.WriteTObject(slice_canvas(ROOT, 'c_tstar_vs_vbb', 't* of the ramps (weighted mean over pixels and temperatures)',
                                    vs_vbb, 'V_{BB} [V]', None, keep, ytitle='t* [#mus]', draw='PL'), 'c_tstar_vs_vbb')
    for vbb in sorted({x['vbb'] for x in results}):
        graphs = []
        for i, chip in enumerate(chips):
            rc = [x for x in results if x['chip'] == chip and x['vbb'] == vbb]
            pts = []
            for ts in sorted({x['temp_set'] for x in rc}):
                m, e = wmean([(x['t'], x['t_err']) for x in rc if x['temp_set'] == ts])
                if np.isfinite(m):
                    pts.append((np.mean([x['temp_meas'] for x in rc if x['temp_set'] == ts]), m, e))
            if pts:
                g = make_graph(ROOT, f'g_tstar_T_{chip}_{num(vbb)}', '', *zip(*pts))
                style_graph(g, COLORS[i % len(COLORS)], 20 + i)
                graphs.append((g, None, chip))
        if graphs:
            d.WriteTObject(slice_canvas(ROOT, f'c_tstar_vs_T_VBB{num(vbb)}', f't* of the ramps (mean over the pixels), V_{{BB}} = {vbb:g} V',
                                        graphs, 'T_{meas} [#circC]', None, keep, ytitle='t* [#mus]', draw='PL'),
                           f'c_tstar_vs_T_VBB{num(vbb)}')
    fout.Close()
    print(f'\nOutput: {args.output}')


if __name__ == '__main__':
    main()
