"""ROOT drawing helpers: graphs, linear fits, canvases of the spectrum fits, slices and mean pulses."""
import math
from itertools import count

import numpy as np

from .discharge import discharge_curve

UID = count()  # ROOT deletes canvases with the same name: every canvas gets a unique one
COLORS = (600 + 1, 632 + 1, 416 + 2, 616 + 1, 800 + 7, 432 + 2)   # kBlue+1, kRed+1, kGreen+2, kMagenta+1, kOrange+7, kCyan+2
PIXEL_COLORS = (632, 600, 418, 807, 1)                            # kRed, kBlue, kGreen+2, kOrange+7; black for the seed
PIXEL_MARKERS = (20, 21, 22, 23, 33)
PALETTE = (1, 632, 600, 418, 807, 880, 432, 920, 801, 860)
LINE_COLOR = {'ka': 600 + 1, 'kb': 416 + 2, 'bkg': 920 + 2}
LINE_LABEL = {'ka': 'K#alpha', 'kb': 'K#beta', 'bkg': 'background'}
SLICE_LABELS = {  # kind of slice -> (label of the fixed variable, x title, slope unit)
    'temperature': lambda v: (f'I_{{reset}} = {v:g} #muA', 'T_{meas} [#circC]', 'mV/#circC'),
    'ireset': lambda v: (f'T_{{set}} = {v:g} #circC', 'I_{reset} [#muA]', 'mV/#muA'),
}


def pm(v, e, unit=''):
    """'v #pm e unit' with 2 significant digits on the error and v rounded to the same decimal."""
    if not (np.isfinite(e) and e > 0):
        return f'{v:.4g} {unit}'.strip()
    d = max(0, 1 - int(math.floor(math.log10(e))))
    return f'{v:.{d}f} #pm {e:.{d}f} {unit}'.strip()


def setup_root():
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.TH1.AddDirectory(False)
    return ROOT


def mkdir(parent, path):
    d = parent
    for part in path.strip('/').split('/'):
        d = d.GetDirectory(part) or d.mkdir(part)
    return d


def bin_edges(values, log):
    """Variable bin edges centred on the measured values (geometric midpoints for a log axis)."""
    v = np.array(sorted(values), dtype=float)
    if len(v) == 1:
        return np.array([v[0] / 2, v[0] * 2]) if log else np.array([v[0] - 1, v[0] + 1])
    if log:
        lv = np.log(v)
        mid = (lv[:-1] + lv[1:]) / 2
        return np.exp(np.r_[2 * lv[0] - mid[0], mid, 2 * lv[-1] - mid[-1]])
    mid = (v[:-1] + v[1:]) / 2
    return np.r_[2 * v[0] - mid[0], mid, 2 * v[-1] - mid[-1]]


def style_graph(g, color, marker=20, line_style=1):
    g.SetMarkerStyle(marker)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    g.SetLineStyle(line_style)
    g.SetMarkerSize(1.1)
    g.SetLineWidth(2)


def make_graph(ROOT, name, title, x, y, ey):
    n = len(x)
    g = ROOT.TGraphErrors(n, np.array(x, float), np.array(y, float), np.zeros(n), np.array(ey, float))
    g.SetName(name)
    g.SetTitle(title)
    return g


def linear_fit(ROOT, g, color, style=1):
    """y = intercept + slope * x, chi2 fit with the y errors, attached to the graph (drawn with it)."""
    if g.GetN() < 2:
        return None
    xs = [g.GetPointX(i) for i in range(g.GetN())]
    f = ROOT.TF1('lin', 'pol1', min(xs), max(xs))
    f.SetLineColor(color)
    f.SetLineStyle(style)
    f.SetLineWidth(2)
    r = g.Fit(f, 'QS0R')
    if int(r) != 0:
        print(f'  linear fit failed for {g.GetName()}')
        return None
    g.GetFunction('lin').ResetBit(ROOT.TF1.kNotDraw)
    g.SetBit(ROOT.TGraph.kNoStats)
    p0, p1, e0, e1 = f.GetParameter(0), f.GetParameter(1), f.GetParError(0), f.GetParError(1)
    cov = r.CovMatrix(0, 1)
    rel = p1 / p0
    rel_err = abs(rel) * math.sqrt(max(0., (e1 / p1) ** 2 + (e0 / p0) ** 2 - 2 * cov / (p0 * p1))) if p1 else e1 / abs(p0)
    return dict(slope=p1, slope_err=e1, intercept=p0, intercept_err=e0, rel_slope=rel, rel_slope_err=rel_err,
                chi2=f.GetChisquare(), ndf=f.GetNDF())


def slope_label(lin, unit):
    return (f': slope {lin["slope"]:+.3f} #pm {lin["slope_err"]:.3f} {unit}'
            f' ({100 * lin["rel_slope"]:+.2f} %/{unit.split("/")[1]}), #chi^{{2}}/ndf {lin["chi2"]:.1f}/{lin["ndf"]}')


def slice_canvas(ROOT, name, title, graphs, xtitle, unit, keep, ytitle='Fe55 K#alpha peak [mV]', draw='P'):
    """graphs: [(TGraphErrors, linear-fit dict or None, legend label)]; legend on top, above the points."""
    c = ROOT.TCanvas(f'{name}_{next(UID)}', title, 900, 700)
    c.SetGrid()
    c.SetLeftMargin(0.12)
    mg = ROOT.TMultiGraph(f'mg_{name}_{next(UID)}', f'{title};{xtitle};{ytitle}')
    for g, _, _ in graphs:
        mg.Add(g, draw)
    mg.Draw('A')
    ys = [g.GetPointY(i) + s * g.GetErrorY(i) for g, _, _ in graphs for i in range(g.GetN()) for s in (-1, 1)]
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or abs(hi) * 0.1 or 1
    mg.SetMinimum(lo - 0.08 * span)
    mg.SetMaximum(hi + (0.12 + 0.11 * len(graphs)) * span)  # room for the legend
    leg = ROOT.TLegend(0.13, 0.89 - 0.05 * (len(graphs) + 0.3), 0.89, 0.89)
    leg.SetMargin(0.12)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.026 if len(graphs) < 7 else 0.022)
    for g, lin, lab in graphs:
        if lin and unit:
            lab += slope_label(lin, unit)
        leg.AddEntry(g, lab, 'pl' if lin or 'L' in draw else 'p')
    leg.Draw()
    c.Modified()
    keep += [mg, leg]
    return c


def text_box(ROOT, x1, y1, x2, y2, lines):
    txt = ROOT.TPaveText(x1, y1, x2, y2, 'NDC')
    txt.SetFillStyle(0)
    txt.SetBorderSize(0)
    txt.SetTextAlign(12)
    for line in lines:
        txt.AddText(line)
    return txt


def curve_graph(ROOT, x, y, color, style=1, width=2):
    g = ROOT.TGraph(len(x), np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    g.SetLineColor(color)
    g.SetLineStyle(style)
    g.SetLineWidth(width)
    return g


def fit_canvas(ROOT, name, h, fit, title, keep):
    """Left: full spectrum (log) with the fit window; right: the fit with its components."""
    c = ROOT.TCanvas(f'{name}_{next(UID)}', title, 1100, 500)
    c.Divide(2, 1)
    c.cd(1)
    ROOT.gPad.SetLogy()
    hc = h.Clone(name + '_full')
    hc.SetTitle(title)
    hc.SetLineColor(ROOT.kBlue + 1)
    hc.GetXaxis().SetRangeUser(0, 1.6 * fit['fit_hi'])
    hc.Draw('hist')
    keep.append(hc)
    for xv in (fit['fit_lo'], fit['fit_hi']):
        line = ROOT.TLine(xv, 0.5, xv, hc.GetMaximum())
        line.SetLineColor(ROOT.kRed + 1)
        line.SetLineStyle(ROOT.kDashed)
        line.Draw()
        keep.append(line)
    c.cd(2)
    ROOT.gPad.SetLeftMargin(0.12)
    hz = h.Clone(name + '_zoom')
    hz.SetTitle('')
    hz.SetMarkerStyle(20)
    hz.SetMarkerSize(0.5)
    hz.SetLineColor(ROOT.kBlack)
    hz.GetXaxis().SetRangeUser(fit['fit_lo'], fit['fit_hi'])
    hz.SetMaximum(1.3 * max(hz.GetMaximum(), float(np.max(fit['curves']['model']))))
    hz.SetMinimum(0)
    hz.Draw('pe')
    cv = fit['curves']
    leg = ROOT.TLegend(0.13, 0.32, 0.42, 0.53)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.AddEntry(hz, 'data', 'pe')
    g = curve_graph(ROOT, cv['x'], cv['model'], ROOT.kRed + 1)
    g.Draw('L same')
    leg.AddEntry(g, 'total', 'l')
    keep += [hz, g, leg]
    for line, d in cv['lines'].items():
        g = curve_graph(ROOT, cv['x'], d['total'], LINE_COLOR.get(line, 1), 3 if line == 'bkg' else 2)
        g.Draw('L same')
        leg.AddEntry(g, LINE_LABEL.get(line, line), 'l')
        keep.append(g)
    lines = [f"#mu_{{K#alpha}} = {pm(fit['mu'], fit['mu_err'], 'mV')}", f"peak = {pm(fit['mean'], fit['mean_err'], 'mV')}",
             f"#sigma_{{K#alpha}} = {pm(fit['sigma'], fit['sigma_err'], 'mV')}"]
    lines += [f"{lab.split(' [')[0]} = {v:.3g}" + (' (fixed)' if fixed else f" #pm {e:.2g}")
              for key, lab, v, e, fixed in fit['shape'] if key != 'step']
    if fit['n_bkg']:
        lines.append(f"N_{{bkg}} = {fit['n_bkg']:.0f} #pm {fit['n_bkg_err']:.0f}")
    lines.append(f"#chi^{{2}}/ndf = {fit['chi2_ndf']:.2f}" + ('' if fit['ok'] else '   FAILED'))
    txt = text_box(ROOT, 0.13, 0.55, 0.5, 0.89, lines)
    txt.Draw()
    leg.Draw()
    keep.append(txt)
    return c


def shapes_canvas(ROOT, name, h, fit, title, keep):
    """Fitted line shapes with their components: solid = line, dotted = Gaussian x exponential (EMG),
    dashed = erfc shelf; Kalpha blue, Kbeta green, total red; linear (left) and log (right) scale."""
    cv = fit['curves']
    c = ROOT.TCanvas(f'{name}_shapes_{next(UID)}', title, 1100, 500)
    c.Divide(2, 1)
    hd = h.Clone(name + '_shapes_data')
    hd.SetTitle(f'{title};{h.GetXaxis().GetTitle()};Counts / {h.GetBinWidth(1):g} mV')
    hd.SetMarkerStyle(20)
    hd.SetMarkerSize(0.5)
    hd.SetMarkerColor(ROOT.kGray + 1)
    hd.SetLineColor(ROOT.kGray + 1)
    hd.GetXaxis().SetRangeUser(fit['fit_lo'], fit['fit_hi'])
    keep.append(hd)
    graphs = [(curve_graph(ROOT, cv['x'], cv['model'], ROOT.kRed + 1, 1, 3), 'total')]
    for line, d in cv['lines'].items():
        col, lab = LINE_COLOR.get(line, 1), LINE_LABEL.get(line, line)
        graphs.append((curve_graph(ROOT, cv['x'], d['total'], col), lab))
        if 'emg' in d:
            graphs.append((curve_graph(ROOT, cv['x'], d['emg'], col, 3), f'{lab}: Gauss #otimes exp'))
            graphs.append((curve_graph(ROOT, cv['x'], d['shelf'], col, 2), f'{lab}: erfc shelf'))
    keep += [g for g, _ in graphs]
    ymax = max(hd.GetMaximum(), float(np.max(cv['model'])))
    pos = [v for d in cv['lines'].values() for arr in d.values() for v in arr if v > 0] or [1.]
    for pad, log in ((1, False), (2, True)):
        c.cd(pad)
        ROOT.gPad.SetLogy(log)
        ROOT.gPad.SetLeftMargin(0.12)
        hd.SetMaximum(ymax * (30 if log else 1.45))
        hd.SetMinimum(max(0.3, 0.5 * min(pos)) if log else 0)
        hd.DrawCopy('pe')
        for g, _ in graphs:
            g.Draw('L same')
    c.cd(1)
    leg = ROOT.TLegend(0.14, 0.62, 0.55, 0.89)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.032)
    leg.AddEntry(hd, 'data', 'pe')
    for g, lab in graphs:
        leg.AddEntry(g, lab, 'l')
    leg.Draw()
    keep.append(leg)
    return c


def baseline_canvas(ROOT, name, h, bfit, title, keep):
    c = ROOT.TCanvas(f'{name}_{next(UID)}', title, 800, 600)
    c.SetLogy()
    h.SetTitle(f'{title};Baseline [mV];Events')
    h.SetLineColor(ROOT.kBlue + 1)
    h.Draw('hist')
    f = ROOT.TF1(f'{name}_gaus_{next(UID)}', 'gaus', *bfit['range'])
    f.SetParameters(*bfit['gaus'])
    f.SetLineColor(ROOT.kRed + 1)
    f.Draw('same')
    txt = text_box(ROOT, 0.62, 0.68, 0.89, 0.89, [
        f"mean = {bfit['mean']:.3f} #pm {bfit['mean_err']:.3f} mV",
        f"#sigma = {bfit['sigma']:.3f} #pm {bfit['sigma_err']:.3f} mV",
        f"#chi^{{2}}/ndf = {bfit['chi2_ndf']:.2f}",
        f"beyond 5#sigma: {100 * bfit['outliers']:.2f}% of {bfit['n']}" + ('' if bfit['ok'] else '   FAILED')])
    txt.Draw()
    keep += [f, txt]
    return c


def map_canvas(ROOT, name, h2, filled, keep):
    """2D map, log x, with the value +- error written in the filled bins."""
    c = ROOT.TCanvas(f'{name}_{next(UID)}', h2.GetTitle(), 900, 700)
    c.SetLogx()
    c.SetRightMargin(0.15)
    h = h2.Clone(f'{h2.GetName()}_draw')
    h.GetXaxis().SetMoreLogLabels()
    if h.GetMinimum(1e-9) > 0:
        h.SetMinimum(h.GetMinimum(1e-9) * 0.98)
    h.Draw('COLZ')
    keep.append(h)
    for ix in range(1, h.GetNbinsX() + 1):
        for iy in range(1, h.GetNbinsY() + 1):
            if filled(ix, iy):
                lab = ROOT.TLatex(math.sqrt(h.GetXaxis().GetBinLowEdge(ix) * h.GetXaxis().GetBinUpEdge(ix)),
                                  h.GetYaxis().GetBinCenter(iy),
                                  f'#splitline{{{h.GetBinContent(ix, iy):.2f}}}{{#pm {h.GetBinError(ix, iy):.2f}}}')
                lab.SetTextAlign(22)
                lab.SetTextSize(0.03)
                lab.Draw()
                keep.append(lab)
    return c


def discharge_canvas(ROOT, name, title, t, m, e, ramp, pf, keep, info=()):
    """Mean pulse with the ramp (green: fitted frames solid, extrapolation to t_ref dashed) and the discharge-curve
    fit (red, extrapolated back to t_ref in blue dashed)."""
    c = ROOT.TCanvas(f'{name}_{next(UID)}', title, 900, 650)
    c.SetGrid()
    c.SetLeftMargin(0.12)
    g = make_graph(ROOT, f'g_{name}', f'{title};Time from trigger [#mus];Baseline - signal [mV]', t, m, e)
    g.SetMarkerStyle(20)
    g.SetMarkerSize(0.5)
    g.Draw('AP')
    g.GetYaxis().SetRangeUser(min(-3., float(np.min(m - e)) - 2), 1.3 * float(np.max(m)) + 2)
    keep.append(g)
    t_hi = max(6., 1.5 * pf['t_stop']) if pf else 6.
    g.GetXaxis().SetLimits(min(-1., float(t[0])), min(float(t[-1]), t_hi))
    lines = []
    if ramp:
        line = lambda tt: ramp['vpeak'] - ramp['k'] * (tt - ramp['t_ref'])
        tr = np.array([ramp['t_first'], ramp['t_last']])
        tx = np.array([min(ramp['t_ref'], ramp['t_first']), ramp['t_first']])
        gr = curve_graph(ROOT, tr, line(tr), ROOT.kGreen + 2, 1, 3)
        grx = curve_graph(ROOT, tx, line(tx), ROOT.kGreen + 2, 2, 2)
        keep += [gr, grx]
        chi = f", #chi^{{2}}/ndf = {ramp['chi2_ndf']:.2f}" if np.isfinite(ramp['chi2_ndf']) else ''
        lines += [f"ramp ({ramp['n_frames']} frames, {ramp['t_first']:g}-{ramp['t_last']:g} #mus{chi}):",
                  f"   V_{{peak}}(t_{{ref}} = {ramp['t_ref']:g} #mus) = {pm(ramp['vpeak'], ramp['vpeak_err'], 'mV')}, "
                  f"k = {pm(ramp['k'], ramp['k_err'], 'mV/#mus')}, maximum {ramp['amp']:.1f} mV"]
    if pf:
        tf = np.linspace(pf['t_start'], pf['t_stop'], 300)
        gf = curve_graph(ROOT, tf, discharge_curve(tf, pf['vpeak'], pf['k'], pf['v_t'], pf['t_ref']), ROOT.kRed + 1, 1, 3)
        tx = np.linspace(min(pf['t_ref'], pf['t_start']), pf['t_start'], 100)
        gx = curve_graph(ROOT, tx, discharge_curve(tx, pf['vpeak'], pf['k'], pf['v_t'], pf['t_ref']), ROOT.kBlue + 1, 2)
        gf.Draw('L same')
        gx.Draw('L same')
        keep += [gf, gx]
        vt = (f"V_{{T}} = {pm(pf['v_t'], pf['v_t_err'], 'mV')} (free, kT/q = {pf['v_t_thermal']:.1f})" if pf['vt_free']
              else f"V_{{T}} = {pf['v_t']:.1f} mV (fixed)")
        lines += ["discharge curve:", f"   V_{{peak}} = {pm(pf['vpeak'], pf['vpeak_err'], 'mV')}, "
                  f"k = I_{{eff}}/C = {pm(pf['k'], pf['k_err'], 'mV/#mus')}", f"   {vt}",
                  f"   #chi^{{2}}/ndf = {pf['chi2_ndf']:.2f}" + ('' if pf['reached_baseline'] else ',  not back at baseline')]
    if ramp:  # on top of the discharge curve
        gr.Draw('L same')
        grx.Draw('L same')
    lines += list(info)
    if lines:
        txt = text_box(ROOT, 0.40, 0.89 - 0.045 * len(lines), 0.89, 0.89, lines)
        txt.Draw()
        keep.append(txt)
    return c


def pulse_overlay(ROOT, name, title, traces, keep):
    """traces: [(label, t, m)] mean pulses as lines."""
    c = ROOT.TCanvas(f'{name}_{next(UID)}', title, 900, 650)
    c.SetGrid()
    c.SetLeftMargin(0.12)
    mg = ROOT.TMultiGraph(f'mg_{name}_{next(UID)}', f'{title};Time from trigger [#mus];Baseline - signal [mV]')
    leg = ROOT.TLegend(0.55, 0.89 - 0.045 * len(traces), 0.89, 0.89)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    for i, (lab, t, m) in enumerate(traces):
        g = curve_graph(ROOT, t, m, PALETTE[i % len(PALETTE)])
        mg.Add(g, 'L')
        leg.AddEntry(g, lab, 'l')
    mg.Draw('A')
    leg.Draw()
    keep += [mg, leg]
    return c
