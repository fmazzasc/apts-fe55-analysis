"""ROOT output of the Fe55 scan: one file per chip (layout in the README and in fe55_scan.py).

Inputs are plain per-run results (see pipeline.py), keyed by run.key = (vbb, ireset, temp_set). Every writer gets a
Writer, which holds ROOT, the output file and the list of objects that must stay alive until they are written.
"""
from collections import defaultdict

import numpy as np

from .common import CENTRAL_PIXELS, ESTIMATORS, capacitance_ff, chip_title, num, pixel_name
from .discharge import ieff_pa
from .lineshape import SHAPE_PARAMS, to_th1
from .plots import (COLORS, PALETTE, PIXEL_COLORS, PIXEL_MARKERS, SLICE_LABELS, UID, baseline_canvas, bin_edges,
                    fit_canvas, linear_fit, make_graph, map_canvas, discharge_canvas, mkdir, pm, pulse_overlay,
                    shapes_canvas, slice_canvas, style_graph)

SELECTION_LABEL = {'seed': 'seed', 'seed_cs1': 'seed, cluster size 1',
                   **{pixel_name(k): f'pixel ({r},{c})' for k, (r, c) in enumerate(CENTRAL_PIXELS)}}
ESTIMATOR_LABEL = {'maximum': 'maximum', 'recovery': 'recovery V_{peak}'}
PEAK_TITLE = 'Fe55 K#alpha peak [mV]'


class Writer:
    def __init__(self, ROOT, fout, chip, fluence):
        self.ROOT, self.fout, self.chip = ROOT, fout, chip
        self.tag = chip_title(chip, fluence)
        self.keep = []

    def put(self, path, obj, name=None):
        """Write obj in the directory path of the output file."""
        d = mkdir(self.fout, path) if path else self.fout
        d.WriteTObject(obj, name or obj.GetName())
        return d


def run_title(chip, run, extra=''):
    return (f'{chip}, V_{{BB}} = {run.vbb:g} V, I_{{reset}} = {run.ireset:g} #muA, '
            f'T = {run.temp_meas:.1f} #circC (set {run.temp_set:g})' + (f', {extra}' if extra else ''))


# ----------------------------------------------------------------------------------------------
# info and tables
# ----------------------------------------------------------------------------------------------
def write_info(w, opts, runs):
    R = w.ROOT
    w.put('info', R.TObjString(opts.config_text), 'config')
    w.put('info', R.TNamed('config_path', str(opts.config_path)))
    w.put('info', R.TNamed('chip', w.chip))
    if opts.fluence is not None:  # 1 MeV n_eq/cm^2
        w.put('info', R.TParameter('double')('fluence', opts.fluence), 'fluence')
    lines = [f'{"VBB":>5} {"Ireset":>7} {"Tset":>5} {"Tmeas":>7}  source run / gain run']
    lines += [f'{r.vbb:>5g} {r.ireset:>7g} {r.temp_set:>5g} {r.temp_meas:>7.2f}  {r.raw.name} / {r.gain_raw.name}' for r in runs]
    w.put('info', R.TObjString('\n'.join(lines)), 'runs')


def write_tree(w, path, name, rows, fields):
    """TTree of numeric rows (dicts), one double branch per field."""
    R = w.ROOT
    d = mkdir(w.fout, path)
    d.cd()
    tree = R.TTree(name, name)
    bufs = {f: np.zeros(1, dtype=np.float64) for f in fields}
    for f, b in bufs.items():
        tree.Branch(f, b, f'{f}/D')
    for row in rows:
        for f, b in bufs.items():
            b[0] = float(row.get(f, np.nan))
        tree.Fill()
    tree.Write()
    w.fout.cd()


PEAK_FIELDS = ('vbb', 'ireset', 'temp_set', 'temp_meas', 'peak', 'peak_err', 'sigma', 'sigma_err', 'chi2_ndf', 'ok',
               'n_entries', 'n_excluded')
RUN_FIELDS = ('vbb', 'ireset', 'temp_set', 'temp_meas', 'row', 'col', 'n_events')
RAMP_FIELDS = RUN_FIELDS + ('t_ref', 'vpeak', 'vpeak_err', 'k', 'k_err', 'cov_vpeak_k', 'chi2_ndf', 'n_frames', 't_first',
                            't_last', 'amp', 'amp_err')
DISCHARGE_FIELDS = RUN_FIELDS + ('t_ref', 'vpeak', 'vpeak_err', 'k', 'k_err', 'v_t', 'v_t_err', 'vt_free', 'v_t_thermal',
                                 'chi2_ndf', 't_start', 't_stop', 'reached_baseline', 'cap', 'cap_err', 'ieff', 'ieff_err')


def peak_rows(results, runs_by_key):
    """Table rows of the Kalpha fits of one selection and estimator: {key: spectrum result}."""
    rows = []
    for key, spec in sorted(results.items()):
        run, fit = runs_by_key[key], spec['fit']
        row = dict(vbb=run.vbb, ireset=run.ireset, temp_set=run.temp_set, temp_meas=run.temp_meas,
                   n_entries=spec['n_entries'], n_excluded=spec.get('n_excluded', 0), ok=0)
        if fit:
            row.update(peak=fit['mean'], peak_err=fit['mean_err'], sigma=fit['sigma'], sigma_err=fit['sigma_err'],
                       chi2_ndf=fit['chi2_ndf'], ok=int(fit['ok']))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------
# slices: a quantity vs T at fixed I_reset and vs I_reset at fixed T, with linear fits
# ----------------------------------------------------------------------------------------------
def write_slices(w, path, points, vbb, ytitle, prefix, min_points, linear, title_tag):
    """points: {(ireset, temp_set): (value, error, temp_meas)}. Returns [(kind, fixed, graph, linear fit)]."""
    out = []
    for kind in ('temperature', 'ireset'):
        groups = defaultdict(list)
        for (ir, ts), (v, e, tm) in points.items():
            groups[ir if kind == 'temperature' else ts].append((tm if kind == 'temperature' else ir, v, e))
        for fixed, pts in sorted(groups.items()):
            label, xtitle, unit = SLICE_LABELS[kind](fixed)
            if len(pts) < min_points:
                continue
            x, y, ey = zip(*sorted(pts))
            name = f'{prefix}_vs_T_Ireset{num(fixed)}' if kind == 'temperature' else f'{prefix}_vs_Ireset_T{num(fixed)}'
            g = make_graph(w.ROOT, f'g_{name}', f'{title_tag}, V_{{BB}} = {vbb:g} V, {label};{xtitle};{ytitle}', x, y, ey)
            style_graph(g, w.ROOT.kBlue + 1)
            lin = linear_fit(w.ROOT, g, w.ROOT.kBlue + 1) if linear else None
            sdir = f'{path}/slices_vs_{kind}'
            w.put(sdir, g)
            w.put(sdir, slice_canvas(w.ROOT, f'c_{name}', g.GetTitle().split(';')[0], [(g, lin, f'V_{{BB}} = {vbb:g} V')],
                                     xtitle, unit, w.keep, ytitle=ytitle), f'c_{name}')
            out.append((kind, fixed, g, lin))
    return out


def write_slice_summary(w, path, slices, ytitle, prefix, what):
    """slices: [(vbb, kind, fixed, graph, lin)]: all VBB overlaid per slice, and slope (/intercept) vs VBB."""
    R = w.ROOT
    by_slice = defaultdict(list)
    for vbb, kind, fixed, g, lin in slices:
        by_slice[(kind, fixed)].append((vbb, g, lin))
    for (kind, fixed), entries in sorted(by_slice.items()):
        label, xtitle, unit = SLICE_LABELS[kind](fixed)
        graphs = []
        for i, (vbb, g, lin) in enumerate(sorted(entries, key=lambda e: e[0])):
            gc = g.Clone(f'{g.GetName()}_VBB{num(vbb)}')
            style_graph(gc, COLORS[i % len(COLORS)], 20 + i)
            if gc.GetFunction('lin'):
                gc.GetFunction('lin').SetLineColor(COLORS[i % len(COLORS)])
            graphs.append((gc, lin, f'V_{{BB}} = {vbb:g} V'))
        name = f'c_{prefix}_vs_{kind}_' + (f'Ireset{num(fixed)}' if kind == 'temperature' else f'T{num(fixed)}')
        w.put(path, slice_canvas(R, name, f'{w.tag}, {label}', graphs, xtitle, unit, w.keep, ytitle=ytitle), name)
    for kind in ('temperature', 'ireset'):
        rows = [(vbb, fixed, lin) for vbb, k, fixed, _, lin in slices if k == kind and lin]
        if not rows:
            continue
        unit = SLICE_LABELS[kind](0)[2]
        for par, ytit, scale in (('slope', f'slope [{unit}]', 1), ('rel_slope', f'slope / intercept [%/{unit.split("/")[1]}]', 100)):
            graphs = []
            for i, fixed in enumerate(sorted({r[1] for r in rows})):
                rr = sorted((r for r in rows if r[1] == fixed), key=lambda r: r[0])
                if len(rr) < 2:
                    continue
                g = make_graph(R, f'g_{par}_vs_vbb_{kind}_{num(fixed)}', f'{w.tag};V_{{BB}} [V];{ytit}', [r[0] for r in rr],
                               [scale * r[2][par] for r in rr], [scale * r[2][par + '_err'] for r in rr])
                style_graph(g, COLORS[i % len(COLORS)], 20 + i)
                graphs.append((g, None, SLICE_LABELS[kind](fixed)[0]))
            if graphs:
                d = f'd({what})/dT' if kind == 'temperature' else f'd({what})/dI_{{reset}}'
                w.put(f'{path}/slopes', slice_canvas(R, f'c_{par}_vs_vbb_{kind}', f'{w.tag}, {d} of the linear fits',
                                                     graphs, 'V_{BB} [V]', None, w.keep, ytitle=ytit, draw='PL'),
                      f'c_{par}_vs_vbb_{kind}')


def maps_for(R, title_tag, vbb, keys, names):
    i_edges = bin_edges({k[1] for k in keys}, log=True)
    t_edges = bin_edges({k[2] for k in keys}, log=False)
    maps = {}
    for name, title in names:
        h2 = R.TH2D(f'h2_{name}_vs_Ireset_T', f'{title_tag}, V_{{BB}} = {vbb:g} V: {title};I_{{reset}} [#muA];T_{{set}} [#circC]',
                    len(i_edges) - 1, i_edges, len(t_edges) - 1, t_edges)
        h2.SetDirectory(0)
        h2.Sumw2()
        maps[name] = h2
    return maps


# ----------------------------------------------------------------------------------------------
# one selection and estimator: spectra, fits, maps, slices
# ----------------------------------------------------------------------------------------------
def write_estimator(w, sel, est, results, runs_by_key, opts):
    """<sel>/<est>/: the Kalpha fits of every run, maps and slices per VBB, summary. Returns the linear fits."""
    R, base = w.ROOT, f'{sel}/{est}'
    what = f'{SELECTION_LABEL[sel]}, {ESTIMATOR_LABEL[est]}'
    xtitle = f'{SELECTION_LABEL[sel].capitalize()} signal ({ESTIMATOR_LABEL[est]}) [mV]'
    names = [('peak', PEAK_TITLE), ('sigma', 'K#alpha #sigma [mV]'), *SHAPE_PARAMS.get(opts.fit.model, ()),
             *((('kbratio', '#mu_{K#beta}/#mu_{K#alpha}'),) if opts.fit.kb_ratio_free else ()),
             ('chi2ndf', '#chi^{2}/ndf'), ('Tmeas', 'Measured copper-plate temperature [#circC]'),
             ('npoints', 'Runs with a good Fe55 fit')]
    slices = []
    for vbb in sorted({k[0] for k in results}):
        vdir = f'{base}/VBB{vbb:g}'
        keys = [k for k in results if k[0] == vbb]
        maps = maps_for(R, f'{w.chip} {what}', vbb, keys, names)
        canvases, points = {}, {}
        for key in sorted(keys):
            run, spec = runs_by_key[key], results[key]
            fit = spec['fit']
            name = f'fe55_Ireset{num(run.ireset)}_T{num(run.temp_set)}'
            title = run_title(w.chip, run, what)
            h = to_th1(R, 'h_' + name.removeprefix('fe55_'), spec['hist'], f'{title};{xtitle};Entries')
            w.put(f'{vdir}/fe55_fits/all', h)
            b = maps['peak'].FindBin(run.ireset, run.temp_set)
            maps['Tmeas'].SetBinContent(b, run.temp_meas)
            if fit is None:
                print(f'  {sel}/{est}: no Kalpha peak found for VBB {vbb:g}, Ireset {run.ireset:g}, T {run.temp_set:g}')
                continue
            c = fit_canvas(R, name, h, fit, title, w.keep)
            w.put(f'{vdir}/fe55_fits/all', c, name)
            w.put(f'{vdir}/fe55_fits/shapes', shapes_canvas(R, name, h, fit, title, w.keep), name + '_shapes')
            canvases[key] = c
            if not fit['ok']:
                print(f'  {sel}/{est}: fit FAILED for VBB {vbb:g}, Ireset {run.ireset:g}, T {run.temp_set:g}: left out')
                continue
            vals = [('peak', fit['mean'], fit['mean_err']), ('sigma', fit['sigma'], fit['sigma_err']),
                    ('chi2ndf', fit['chi2_ndf'], 0), ('npoints', 1, 0), *((k, v, e) for k, _, v, e, _ in fit['shape'])]
            for m, v, e in vals:
                maps[m].SetBinContent(b, v)
                maps[m].SetBinError(b, e)
            points[(run.ireset, run.temp_set)] = (fit['mean'], fit['mean_err'], run.temp_meas)
        for h2 in maps.values():
            w.put(vdir, h2)
        npts = maps['npoints']
        if points:
            w.put(vdir, map_canvas(R, 'c_h2_peak', maps['peak'], lambda ix, iy: npts.GetBinContent(ix, iy) > 0, w.keep),
                  'c_h2_peak')
        for kind, fixed, g, lin in write_slices(w, vdir, points, vbb, PEAK_TITLE, 'peak', opts.min_points,
                                                opts.linear_fit, f'{w.chip} {what}'):
            slices.append((vbb, kind, fixed, g, lin))
            sub = f'vs_temperature/Ireset_{num(fixed)}' if kind == 'temperature' else f'vs_ireset/T_{num(fixed)}'
            for key, c in canvases.items():  # the fits entering this slice
                if (key[1] if kind == 'temperature' else key[2]) == fixed:
                    w.put(f'{vdir}/fe55_fits/{sub}', c, f'fe55_Ireset{num(key[1])}_T{num(key[2])}')
            if lin:
                unit = SLICE_LABELS[kind](fixed)[2]
                print(f"  {sel:>9}/{est:<8} VBB {vbb:>4g}, vs {kind:>11} at {fixed:>5g}: slope {lin['slope']:+8.3f} +- "
                      f"{lin['slope_err']:.3f} {unit.replace('#mu', 'u').replace('#circ', '')}, chi2/ndf {lin['chi2']:.1f}/{lin['ndf']}")
    write_slice_summary(w, f'{base}/summary', slices, PEAK_TITLE, 'peak', 'peak')
    return slices


def write_baseline(w, sel, maxres, runs_by_key, opts):
    """<sel>/baseline/: Gaussian fits of the per-event baseline (DC level of the node), noise, maps and slices."""
    R, base = w.ROOT, f'{sel}/baseline'
    names = [('baseline', 'Baseline (DC level of the node, Gaussian fit) [mV]'),
             ('baseline_width', 'Baseline event-to-event #sigma [mV]'),
             ('noise', 'Noise (RMS of the pre-trigger frames) [mV]'), ('nbaseline', 'Runs with a baseline')]
    slices, peak_vs_baseline = [], []
    for vbb in sorted({k[0] for k in maxres}):
        vdir = f'{base}/VBB{vbb:g}'
        keys = [k for k in maxres if k[0] == vbb]
        maps = maps_for(R, f'{w.chip} {SELECTION_LABEL[sel]}', vbb, keys, names)
        points, pvb = {}, []
        for key in sorted(keys):
            run, res = runs_by_key[key], maxres[key][sel]
            bf, b = res['baseline'], maps['baseline'].FindBin(run.ireset, run.temp_set)
            name = f'baseline_Ireset{num(run.ireset)}_T{num(run.temp_set)}'
            h = to_th1(R, 'h_' + name, bf['hist'])
            w.put(f'{vdir}/baseline_fits', h)
            w.put(f'{vdir}/baseline_fits', baseline_canvas(R, name, h, bf, run_title(w.chip, run, SELECTION_LABEL[sel]), w.keep), name)
            if not bf['ok']:
                print(f'  {sel}: baseline fit FAILED for VBB {vbb:g}, Ireset {run.ireset:g}, T {run.temp_set:g}')
                continue
            for m, v, e in (('baseline', bf['mean'], bf['mean_err']), ('baseline_width', bf['sigma'], bf['sigma_err']),
                            ('noise', res['noise'], 0), ('nbaseline', 1, 0)):
                maps[m].SetBinContent(b, v)
                maps[m].SetBinError(b, e)
            points[(run.ireset, run.temp_set)] = (bf['mean'], bf['mean_err'], run.temp_meas)
            fit = res['spectrum']['fit']
            if fit and fit['ok']:
                pvb.append((bf['mean'], fit['mean'], bf['mean_err'], fit['mean_err']))
        for h2 in maps.values():
            w.put(vdir, h2)
        slices += [(vbb, *s) for s in write_slices(w, vdir, points, vbb, 'Baseline [mV]', 'baseline', opts.min_points,
                                                    opts.linear_fit, f'{w.chip} {SELECTION_LABEL[sel]}')]
        if pvb:
            g = R.TGraphErrors(len(pvb), *(np.array(c, dtype=float) for c in zip(*pvb)))
            g.SetName('g_peak_vs_baseline')
            g.SetTitle(f'{w.chip}, V_{{BB}} = {vbb:g} V, all runs;Baseline [mV];Fe55 K#alpha peak (maximum) [mV]')
            style_graph(g, R.kBlue + 1)
            w.put(vdir, g)
            peak_vs_baseline.append((vbb, g))
    write_slice_summary(w, f'{base}/summary', slices, 'Baseline [mV]', 'baseline', 'baseline')
    if peak_vs_baseline:
        graphs = []
        for i, (vbb, g) in enumerate(peak_vs_baseline):
            gc = g.Clone(f'g_peak_vs_baseline_VBB{num(vbb)}')
            style_graph(gc, COLORS[i % len(COLORS)], 20 + i)
            graphs.append((gc, None, f'V_{{BB}} = {vbb:g} V'))
        w.put(f'{base}/summary', slice_canvas(R, 'c_peak_vs_baseline', f'{w.tag}, all runs', graphs, 'Baseline [mV]',
                                              None, w.keep, ytitle='Fe55 K#alpha peak (maximum) [mV]'), 'c_peak_vs_baseline')


# ----------------------------------------------------------------------------------------------
# discharge: fits of the mean Kalpha pulses
# ----------------------------------------------------------------------------------------------
def write_discharge(w, pulses, runs_by_key, base='discharge'):
    """pulses: {(vbb, ireset, temp_set, pixel index): dict(pulse, window, ramp, discharge, error, discharge_error,
    cap, ieff, ...)} (pipeline.pixel_pulses). Writes the mean pulses with their ramp and discharge-curve fits,
    mean-pulse overlays and k, V_T, I_eff, I_leak vs I_reset / T (from the discharge curve). Returns the
    I_eff = m I_reset - I_leak fits as rows."""
    R = w.ROOT
    leak_rows = []
    for key in sorted(pulses):
        vbb, ir, ts, k = key
        p, run = pulses[key], runs_by_key[key[:3]]
        r, c = CENTRAL_PIXELS[k]
        name = f'pulse_Ireset{num(ir)}_T{num(ts)}'
        if not p['pulse']:
            continue
        pu, pf = p['pulse'], p['discharge']
        info = []
        if pf and np.isfinite(p.get('ieff', np.nan)):
            info.append(f"I_{{eff}} = {pm(p['ieff'], p['ieff_err'], 'pA')}  (C = {p['cap']:.2f} fF, {p['cap_src']})")
        lo, hi, src = p['window']
        info.append(f"{pu['n']} K#alpha events, {lo:.1f}-{hi:.1f} mV ({src})")
        for what, lab in (('error', 'ramp'), ('discharge_error', 'discharge curve')):
            if p[what]:
                info.append(f"{lab} FAILED: {p[what]}")
        title = run_title(w.chip, run, f'pixel ({r},{c})')
        w.put(f'{base}/VBB{vbb:g}/pixel_{r}{c}/discharge_fits',
              discharge_canvas(R, name, title, pu['t'], pu['m'], pu['e'], p['ramp'], pf, w.keep, info), name)

    for vbb in sorted({k[0] for k in pulses}):
        vdir = f'{base}/VBB{vbb:g}'
        temps = sorted({k[2] for k in pulses if k[0] == vbb})
        currents = sorted({k[1] for k in pulses if k[0] == vbb})
        sel = {k: p for k, p in pulses.items() if k[0] == vbb}
        good = {k: p for k, p in sel.items() if p['discharge']}
        for k, (r, c) in enumerate(CENTRAL_PIXELS):
            for kind, groups in (('ireset', temps), ('temperature', currents)):
                for fixed in groups:
                    tr = [(f'I_{{reset}} = {key[1]:g} #muA' if kind == 'ireset' else f"T = {runs_by_key[key[:3]].temp_meas:.1f} #circC",
                           p['pulse']['t'], p['pulse']['m'])
                          for key, p in sorted(sel.items()) if key[3] == k and p['pulse']
                          and (key[2] if kind == 'ireset' else key[1]) == fixed]
                    if len(tr) < 2:
                        continue
                    sub = f'T{num(fixed)}' if kind == 'ireset' else f'Ireset{num(fixed)}'
                    fix = f'T_{{set}} = {fixed:g} #circC' if kind == 'ireset' else f'I_{{reset}} = {fixed:g} #muA'
                    w.put(f'{vdir}/pixel_{r}{c}/mean_pulses_vs_{kind}',
                          pulse_overlay(R, f'c_{sub}', f'{w.chip}, V_{{BB}} = {vbb:g} V, pixel ({r},{c}), {fix}', tr, w.keep),
                          f'c_{sub}')

        def graphs_for(xkey, fixed_pos, fixed, ykey):
            out = []
            for k, (r, c) in enumerate(CENTRAL_PIXELS):
                pts = sorted((xkey(key), p) for key, p in good.items() if key[3] == k and key[fixed_pos] == fixed
                             and np.isfinite(p[ykey] if ykey in p else p['discharge'][ykey]))
                if len(pts) < 2:
                    continue
                val = lambda p, f: p[f] if f in p else p['discharge'][f]
                g = make_graph(R, f'g_{ykey}_{fixed_pos}_{num(fixed)}_px{r}{c}', '', [x for x, _ in pts],
                               [val(p, ykey) for _, p in pts], [val(p, ykey + '_err') for _, p in pts])
                style_graph(g, PIXEL_COLORS[k], PIXEL_MARKERS[k])
                out.append((k, g, pts))
            return out

        print(f'\nVBB {vbb:g} V: I_eff = m * I_reset - I_leak')
        leak = defaultdict(list)
        for ts in temps:
            sub = f'{w.tag}, V_{{BB}} = {vbb:g} V, T_{{set}} = {ts:g} #circC'
            for ykey, ytitle in (('k', 'k = I_{eff}/C [mV/#mus]'), ('v_t', 'V_{T} [mV]')):
                gs = [(g, None, SELECTION_LABEL[pixel_name(k)]) for k, g, _ in graphs_for(lambda key: key[1], 2, ts, ykey)]
                if gs:
                    w.put(vdir, slice_canvas(R, f'c_{ykey}_vs_ireset_T{num(ts)}', sub, gs, 'I_{reset} [#muA]', None, w.keep,
                                             ytitle=ytitle, draw='PL'), f'c_{ykey}_vs_ireset_T{num(ts)}')
            gi = []
            for k, g, pts in graphs_for(lambda key: key[1], 2, ts, 'ieff'):
                r, c = CENTRAL_PIXELS[k]
                lin = linear_fit(R, g, PIXEL_COLORS[k])
                lab = f'pixel ({r},{c})'
                if lin:
                    lab += (f": m = {lin['slope']:.1f} #pm {lin['slope_err']:.1f} pA/#muA, I_{{leak}} = {-lin['intercept']:.1f}"
                            f" #pm {lin['intercept_err']:.1f} pA, #chi^{{2}}/ndf {lin['chi2']:.1f}/{lin['ndf']}")
                    tm = float(np.mean([runs_by_key[(vbb, x, ts)].temp_meas for x, _ in pts]))
                    leak[k].append((tm, -lin['intercept'], lin['intercept_err']))
                    leak_rows.append(dict(vbb=vbb, temp_set=ts, temp_meas=tm, row=r, col=c, m=lin['slope'],
                                          m_err=lin['slope_err'], ileak=-lin['intercept'], ileak_err=lin['intercept_err'],
                                          n=len(pts)))
                    print(f"  T {ts:>4g}, pixel ({r},{c}): m = {lin['slope']:7.1f} +- {lin['slope_err']:5.1f} pA/uA, "
                          f"I_leak = {-lin['intercept']:7.1f} +- {lin['intercept_err']:5.1f} pA ({len(pts)} currents)")
                gi.append((g, None, lab))
            if gi:
                w.put(vdir, slice_canvas(R, f'c_ieff_vs_ireset_T{num(ts)}', sub, gi, 'I_{reset} [#muA]', None, w.keep,
                                         ytitle='I_{eff} [pA]'), f'c_ieff_vs_ireset_T{num(ts)}')
        for ir in currents:
            gt = [(g, None, SELECTION_LABEL[pixel_name(k)])
                  for k, g, _ in graphs_for(lambda key: runs_by_key[key[:3]].temp_meas, 1, ir, 'ieff')]
            if gt:
                w.put(vdir, slice_canvas(R, f'c_ieff_vs_temperature_Ireset{num(ir)}',
                                         f'{w.tag}, V_{{BB}} = {vbb:g} V, I_{{reset}} = {ir:g} #muA', gt, 'T_{meas} [#circC]',
                                         None, w.keep, ytitle='I_{eff} [pA]', draw='PL'), f'c_ieff_vs_temperature_Ireset{num(ir)}')
        gl = []
        for k, (r, c) in enumerate(CENTRAL_PIXELS):
            if leak[k]:
                x, y, ey = zip(*sorted(leak[k]))
                g = make_graph(R, f'g_ileak_px{r}{c}', '', x, y, ey)
                style_graph(g, PIXEL_COLORS[k], PIXEL_MARKERS[k])
                gl.append((g, None, f'pixel ({r},{c})'))
        if gl:
            w.put(vdir, slice_canvas(R, 'c_ileak_vs_temperature', f'{w.tag}, V_{{BB}} = {vbb:g} V', gl, 'T_{meas} [#circC]',
                                     None, w.keep, ytitle='I_{leak} = -intercept [pA]', draw='PL'), 'c_ileak_vs_temperature')
    return leak_rows


def add_capacitance(pulses, rec_rows):
    """C = 1640 e / Kalpha amplitude of each run and pixel (the recovery peak of the pixel selection when its fit is
    good, else V_peak of the ramp of the mean pulse) and I_eff = k C with k of the discharge curve. Adds cap,
    cap_err, cap_src, ieff, ieff_err to the entries."""
    peaks = {}
    for k in range(len(CENTRAL_PIXELS)):
        for row in rec_rows.get(pixel_name(k), []):
            if row['ok']:
                peaks[(row['vbb'], row['ireset'], row['temp_set'], k)] = (row['peak'], row['peak_err'])
    for key, p in pulses.items():
        p.update(cap=np.nan, cap_err=np.nan, cap_src='', ieff=np.nan, ieff_err=np.nan)
        if key in peaks:
            amp, src = peaks[key], 'recovery K#alpha peak'
        elif p['ramp']:
            amp, src = (p['ramp']['vpeak'], p['ramp']['vpeak_err']), 'ramp of the mean pulse'
        else:
            continue
        p['cap'], p['cap_err'] = capacitance_ff(*amp)
        p['cap_src'] = src
        if p['discharge']:
            p['ieff'], p['ieff_err'] = ieff_pa(p['discharge']['k'], p['discharge']['k_err'], p['cap'], p['cap_err'])


def _rows(pulses, runs_by_key, which, fields):
    rows = []
    for key, p in sorted(pulses.items()):
        if not p[which]:
            continue
        r, c = CENTRAL_PIXELS[key[3]]
        run = runs_by_key[key[:3]]
        row = dict(vbb=run.vbb, ireset=run.ireset, temp_set=run.temp_set, temp_meas=run.temp_meas, row=r, col=c,
                   n_events=p['pulse']['n'], cap=p['cap'], cap_err=p['cap_err'], ieff=p['ieff'], ieff_err=p['ieff_err'])
        row.update({f: float(v) for f, v in p[which].items() if f in fields})
        rows.append(row)
    return rows


def ramp_rows(pulses, runs_by_key):
    """Table rows of the ramps of the mean pulses (recovery estimator)."""
    return _rows(pulses, runs_by_key, 'ramp', RAMP_FIELDS)


def discharge_rows(pulses, runs_by_key):
    """Table rows of the discharge-curve fits of the mean pulses."""
    return _rows(pulses, runs_by_key, 'discharge', DISCHARGE_FIELDS)


# ----------------------------------------------------------------------------------------------
# comparisons
# ----------------------------------------------------------------------------------------------
def peak_points(rows, vbb, ts):
    """{ireset: (peak, error)} of the good fits at (vbb, temp_set)."""
    return {r['ireset']: (r['peak'], r['peak_err']) for r in rows if r['ok'] and r['vbb'] == vbb and r['temp_set'] == ts}


def write_pixel_comparison(w, table, max_dev):
    """comparison/pixels/<estimator>/VBB<v>/: Kalpha peak vs I_reset of the four pixels and the seed, and the
    I_reset slope of each pixel vs T. Points further than max_dev from the median of the pixels are dropped."""
    R = w.ROOT
    for est in ESTIMATORS:
        sels = [s for s in [pixel_name(k) for k in range(len(CENTRAL_PIXELS))] + ['seed'] if (s, est) in table]
        if len([s for s in sels if s != 'seed']) < 2:
            continue
        rows_all = [r for s in sels for r in table[(s, est)]]
        for vbb in sorted({r['vbb'] for r in rows_all}):
            slopes = defaultdict(list)
            for ts in sorted({r['temp_set'] for r in rows_all if r['vbb'] == vbb}):
                pts = {s: peak_points(table[(s, est)], vbb, ts) for s in sels}
                graphs = []
                for i, s in enumerate(sels):
                    keep_pts = []
                    for ir, (v, e) in sorted(pts[s].items()):
                        others = [pts[o][ir][0] for o in sels if o != 'seed' and ir in pts[o]]
                        med = float(np.median(others)) if others else v
                        if abs(v / med - 1) > max_dev:
                            print(f'  comparison/pixels/{est}: {s} VBB {vbb:g} T {ts:g} Ireset {ir:g}: {v:.1f} mV, '
                                  f'{100 * (v / med - 1):+.0f}% from the median of the pixels: dropped')
                            continue
                        keep_pts.append((ir, v, e))
                    if len(keep_pts) < 2:
                        continue
                    col = PIXEL_COLORS[i] if s != 'seed' else R.kBlack
                    g = make_graph(R, f'g_{s}_T{num(ts)}', '', *zip(*keep_pts))
                    style_graph(g, col, PIXEL_MARKERS[i] if s != 'seed' else 33)
                    lin = linear_fit(R, g, col)
                    graphs.append((g, lin, SELECTION_LABEL[s]))
                    if lin and s != 'seed':
                        slopes[s].append((np.mean([r['temp_meas'] for r in table[(s, est)] if r['vbb'] == vbb and r['temp_set'] == ts]),
                                          lin['slope'], lin['slope_err']))
                if graphs:
                    w.put(f'comparison/pixels/{est}/VBB{vbb:g}',
                          slice_canvas(R, f'c_peak_vs_Ireset_T{num(ts)}', f'{w.tag}, {ESTIMATOR_LABEL[est]}, V_{{BB}} = {vbb:g} V, '
                                       f'T_{{set}} = {ts:g} #circC', graphs, 'I_{reset} [#muA]', 'mV/#muA', w.keep),
                          f'c_peak_vs_Ireset_T{num(ts)}')
            gs = []
            for i, s in enumerate(sels):
                if slopes.get(s):
                    g = make_graph(R, f'g_slope_{s}', '', *zip(*sorted(slopes[s])))
                    style_graph(g, PIXEL_COLORS[i], PIXEL_MARKERS[i])
                    gs.append((g, None, SELECTION_LABEL[s]))
            if gs:
                w.put(f'comparison/pixels/{est}/VBB{vbb:g}',
                      slice_canvas(R, 'c_slope_vs_T', f'{w.tag}, {ESTIMATOR_LABEL[est]}, V_{{BB}} = {vbb:g} V', gs,
                                   'T_{meas} [#circC]', None, w.keep, ytitle='dPeak/dI_{reset} [mV/#muA]', draw='PL'),
                      'c_slope_vs_T')


def write_estimator_comparison(w, table, pulses):
    """comparison/estimators/VBB<v>/<selection>/: Kalpha peak vs I_reset with the maximum (open markers, dashed fit),
    the recovery estimator (full markers, solid fit) and, for the pixels, V_peak of the ramp of the mean Kalpha pulse
    (crosses);
    the I_reset slope vs T of both estimators. summary/: the slopes vs VBB. Returns the slope rows."""
    R = w.ROOT
    slope_rows = []
    for sel in sorted({s for s, _ in table}):
        if (sel, 'maximum') not in table or (sel, 'recovery') not in table:
            continue
        k_px = [pixel_name(k) for k in range(len(CENTRAL_PIXELS))].index(sel) if sel.startswith('pixel_') else None
        rows = table[(sel, 'maximum')] + table[(sel, 'recovery')]
        for vbb in sorted({r['vbb'] for r in rows}):
            temps = sorted({r['temp_set'] for r in rows if r['vbb'] == vbb})
            for i, ts in enumerate(temps):
                graphs = []
                for est, marker, style in (('maximum', 24, 2), ('recovery', 20, 1)):
                    pts = sorted(peak_points(table[(sel, est)], vbb, ts).items())
                    if len(pts) < 2:
                        continue
                    g = make_graph(R, f'g_{sel}_{est}_T{num(ts)}', '', [p[0] for p in pts], [p[1][0] for p in pts],
                                   [p[1][1] for p in pts])
                    style_graph(g, R.kBlue + 1 if est == 'recovery' else R.kRed + 1, marker)
                    lin = linear_fit(R, g, g.GetLineColor(), style)
                    graphs.append((g, lin, ESTIMATOR_LABEL[est]))
                    if lin:
                        tm = float(np.mean([r['temp_meas'] for r in table[(sel, est)] if r['vbb'] == vbb and r['temp_set'] == ts]))
                        slope_rows.append(dict(selection=sel, estimator=est, vbb=vbb, temp_set=ts, temp_meas=tm, **lin))
                if k_px is not None:
                    pts = sorted((key[1], p['ramp']) for key, p in pulses.items()
                                 if key[0] == vbb and key[2] == ts and key[3] == k_px and p['ramp'])
                    if pts:
                        g = make_graph(R, f'g_{sel}_meanpulse_T{num(ts)}', '', [p[0] for p in pts],
                                       [p[1]['vpeak'] for p in pts], [p[1]['vpeak_err'] for p in pts])
                        style_graph(g, R.kGreen + 2, 34)
                        graphs.append((g, None, 'ramp of the mean K#alpha pulse'))
                if graphs:
                    w.put(f'comparison/estimators/VBB{vbb:g}/{sel}',
                          slice_canvas(R, f'c_peak_vs_Ireset_T{num(ts)}', f'{w.tag}, {SELECTION_LABEL[sel]}, V_{{BB}} = {vbb:g} V, '
                                       f'T_{{set}} = {ts:g} #circC', graphs, 'I_{reset} [#muA]', 'mV/#muA', w.keep),
                          f'c_peak_vs_Ireset_T{num(ts)}')
            gs = []
            for est, marker, style in (('maximum', 24, 2), ('recovery', 20, 1)):
                pts = sorted((r['temp_meas'], r['slope'], r['slope_err']) for r in slope_rows
                             if r['selection'] == sel and r['estimator'] == est and r['vbb'] == vbb)
                if pts:
                    g = make_graph(R, f'g_slope_{sel}_{est}', '', *zip(*pts))
                    style_graph(g, R.kBlue + 1 if est == 'recovery' else R.kRed + 1, marker, style)
                    gs.append((g, None, ESTIMATOR_LABEL[est]))
            if gs:
                w.put(f'comparison/estimators/VBB{vbb:g}/{sel}',
                      slice_canvas(R, 'c_slope_vs_T', f'{w.tag}, {SELECTION_LABEL[sel]}, V_{{BB}} = {vbb:g} V', gs,
                                   'T_{meas} [#circC]', None, w.keep, ytitle='dPeak/dI_{reset} [mV/#muA]', draw='PL'),
                      'c_slope_vs_T')
    # summary: I_reset slope vs VBB at each temperature, both estimators
    for sel in sorted({r['selection'] for r in slope_rows}):
        gs = []
        temps = sorted({r['temp_set'] for r in slope_rows if r['selection'] == sel})
        for i, ts in enumerate(temps):
            for est, marker, style in (('maximum', 24 + i, 2), ('recovery', 20 + i, 1)):
                pts = sorted((r['vbb'], r['slope'], r['slope_err']) for r in slope_rows
                             if r['selection'] == sel and r['estimator'] == est and r['temp_set'] == ts)
                if len(pts) < 2:
                    continue
                g = make_graph(R, f'g_slope_vbb_{sel}_{est}_T{num(ts)}', '', *zip(*pts))
                style_graph(g, COLORS[i % len(COLORS)], marker, style)
                gs.append((g, None, f'{ESTIMATOR_LABEL[est]}, T_{{set}} = {ts:g} #circC'))
        if gs:
            w.put('summary', slice_canvas(R, f'c_slope_ireset_vs_vbb_{sel}', f'{w.tag}, {SELECTION_LABEL[sel]}: dPeak/dI_{{reset}}',
                                          gs, 'V_{BB} [V]', None, w.keep, ytitle='dPeak/dI_{reset} [mV/#muA]', draw='PL'),
                  f'c_slope_ireset_vs_vbb_{sel}')
    return slope_rows


def write_estimator_vbb_summary(w, slices_by):
    """summary/: dPeak/dT vs VBB at each I_reset, maximum and recovery, per selection (from the slice fits)."""
    R = w.ROOT
    for sel in sorted({s for s, _ in slices_by}):
        gs = []
        for est, base_marker, style in (('maximum', 24, 2), ('recovery', 20, 1)):
            rows = [(vbb, fixed, lin) for vbb, kind, fixed, _, lin in slices_by.get((sel, est), []) if kind == 'temperature' and lin]
            for i, ir in enumerate(sorted({r[1] for r in rows})):
                pts = sorted((r[0], r[2]['slope'], r[2]['slope_err']) for r in rows if r[1] == ir)
                if len(pts) < 2:
                    continue
                g = make_graph(R, f'g_slope_T_vbb_{sel}_{est}_I{num(ir)}', '', *zip(*pts))
                style_graph(g, PALETTE[(i + 1) % len(PALETTE)], base_marker + i, style)
                gs.append((g, None, f'{ESTIMATOR_LABEL[est]}, I_{{reset}} = {ir:g} #muA'))
        if gs and any('recovery' in g[2] for g in gs):
            w.put('summary', slice_canvas(R, f'c_slope_temperature_vs_vbb_{sel}', f'{w.tag}, {SELECTION_LABEL[sel]}: dPeak/dT',
                                          gs, 'V_{BB} [V]', None, w.keep, ytitle='dPeak/dT [mV/#circC]', draw='PL'),
                  f'c_slope_temperature_vs_vbb_{sel}')
