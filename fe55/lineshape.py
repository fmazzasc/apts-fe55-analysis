"""Fe55 spectrum and baseline fits (RooFit / TF1).

The functions return plain Python / numpy data (no ROOT object), so that they can run in worker processes:
histograms as dict(xmin, xmax, counts[0..nbins+1]) (see hist_to_root in plots.py).

Line models (fit.model):
    ka         Kalpha Gaussian
    ka_kb      Kalpha + Kbeta Gaussians, Kbeta mean = 6.490/5.895 x Kalpha mean, same relative width
    cb_ka_kb   one-sided (low-side tail) Crystal Balls with common sigma, alpha and n
    emg_ka_kb  each line: Gaussian convolved with a low-side exponential of mean loss beta*sigma (EMG) plus a flat
               shelf below the line (erfc step) of height S/sigma relative to the line area; beta and S common.
               The peak is the maximum (mode) of the Kalpha line, below mu; its error from 200 parameter sets
               drawn from the fit covariance. beta is fixed at its lower limit when compatible with it.
Optional first order Chebychev background (fit.background).
"""
import math

import numpy as np

from .common import KB_OVER_KA

MODELS = ('ka', 'ka_kb', 'cb_ka_kb', 'emg_ka_kb')
SHAPE_PARAMS = {  # line-shape parameters of each model: (map name, title), one h2 map each
    'cb_ka_kb': (('alpha', 'Crystal Ball #alpha'), ('ncb', 'Crystal Ball n')),
    'emg_ka_kb': (('beta', 'EMG tail slope #beta [#sigma]'), ('step', 'Shelf S (shelf counts per #sigma / line counts)')),
}


def init_root(fit_opts):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
    ic = ROOT.RooAbsReal.defaultIntegratorConfig()  # numerical normalization of the EMG: precise enough for Hesse
    ic.setEpsAbs(fit_opts.integrator_eps)
    ic.setEpsRel(fit_opts.integrator_eps)
    return ROOT


def histogram(values, bin_width, hist_max=None):
    """Spectrum of the finite values from 0 to the largest one, at most hist_max (above: overflow)."""
    v = values[np.isfinite(values)].astype(np.float64)
    top = max(bin_width * 10, float(v.max()) if len(v) else 1.)
    if hist_max:  # a few events far outside the gain calibration (up to 1e8 mV on W22S7B03) would make ~1e8 bins
        top = min(top, float(hist_max))
    nbins = int(math.ceil(top / bin_width))
    xmax = nbins * bin_width
    counts = np.zeros(nbins + 2)
    idx = np.where(v < 0, 0, np.where(v >= xmax, nbins + 1, np.floor(v / bin_width).astype(np.int64) + 1))
    np.add.at(counts, idx, 1)
    return dict(xmin=0., xmax=xmax, counts=counts)


def to_th1(ROOT, name, hd, title=';Signal [mV];Entries'):
    n = len(hd['counts']) - 2
    h = ROOT.TH1D(name, title, n, hd['xmin'], hd['xmax'])
    h.SetDirectory(0)
    h.SetStats(0)
    for i, c in enumerate(hd['counts']):
        if c:
            h.SetBinContent(i, c)
    h.SetEntries(float(hd['counts'].sum()))
    return h


def peak_guess(h, fit_opts, threshold):
    """Kalpha starting value: the tallest local maximum of the smoothed spectrum above the low-amplitude continuum."""
    if fit_opts.peak_guess:
        return fit_opts.peak_guess
    lo = max(fit_opts.peak_search_min, 2 * threshold)
    hs = h.Clone(h.GetName() + '_smooth')
    hs.SetDirectory(0)
    hs.Smooth(2)
    best, best_x = -1, None
    for b in range(hs.FindBin(lo) + 1, hs.GetNbinsX()):
        c = hs.GetBinContent(b)
        if c > best and c >= hs.GetBinContent(b - 1) and c >= hs.GetBinContent(b + 1):
            best, best_x = c, hs.GetBinCenter(b)
    return best_x


def fit_spectrum(ROOT, name, values, fit_opts, threshold, guess=None):
    """Histogram of values, Kalpha search (unless guess is given; a peak_guess of the config wins) and fit.
    dict(hist, fit (None if no peak), n_entries, n_overflow)."""
    hd = histogram(values, fit_opts.bin_width, fit_opts.hist_max_mv)
    h = to_th1(ROOT, name, hd)
    guess = fit_opts.peak_guess or guess or peak_guess(h, fit_opts, threshold)
    return dict(hist=hd, fit=fit_fe55(ROOT, h, guess, fit_opts) if guess else None,
                n_entries=int(np.isfinite(values).sum()), n_overflow=int(hd['counts'][-1]))


def fit_fe55(ROOT, h, guess, opts):
    """Fit the Kalpha peak of the spectrum h around guess [mV] with the model opts.model."""
    if opts.model not in MODELS:
        raise ValueError(f'unknown fit model {opts.model!r}')
    lo, hi = guess * opts.fit_window[0], guess * opts.fit_window[1]
    x = ROOT.RooRealVar('x', 'Signal [mV]', lo, hi)
    data = ROOT.RooDataHist('data', 'spectrum', ROOT.RooArgList(x), ROOT.RooFit.Import(h))
    n_tot = max(1., h.Integral(h.FindBin(lo), h.FindBin(hi)))

    mean = ROOT.RooRealVar('mean_ka', 'K#alpha mean', guess, guess * opts.mean_range[0], guess * opts.mean_range[1])
    sigma = ROOT.RooRealVar('sigma_ka', 'K#alpha sigma', opts.sigma_start * guess, opts.sigma_range[0] * guess,
                            opts.sigma_range[1] * guess)
    n_ka = ROOT.RooRealVar('n_ka', 'N K#alpha', 0.7 * n_tot, 0, 2 * n_tot)
    ratio = ROOT.RooRealVar('kb_over_ka', 'K#beta/K#alpha', KB_OVER_KA, *opts.kb_ratio_range)
    ratio.setConstant(not opts.kb_ratio_free)
    mean_kb = ROOT.RooFormulaVar('mean_kb', '@0*@1', ROOT.RooArgList(mean, ratio))
    keep = [x, data, mean, sigma, n_ka, ratio, mean_kb]

    def par(name, title, key):  # shape parameter from <key>_start / _range / _fix
        start, rng, fix = (getattr(opts, f'{key}_{k}') for k in ('start', 'range', 'fix'))
        v = ROOT.RooRealVar(name, title, start if fix is None else fix, *rng)
        if fix is not None:
            v.setVal(fix)
            v.setConstant(True)
        keep.append(v)
        return v

    sigma_kb = sigma if opts.common_sigma else ROOT.RooFormulaVar('sigma_kb', '@0*@1', ROOT.RooArgList(sigma, ratio))
    keep.append(sigma_kb)
    shape, terms, beta, step = [], {}, None, None  # shape: (map key, label, RooRealVar)
    if opts.model == 'cb_ka_kb':
        alpha, n_cb = par('alpha_cb', '#alpha', 'cb_alpha'), par('n_cb', 'n', 'cb_n')
        ka = ROOT.RooCBShape('ka', 'K#alpha', x, mean, sigma, alpha, n_cb)
        kb = ROOT.RooCBShape('kb', 'K#beta', x, mean_kb, sigma_kb, alpha, n_cb)
        shape = [('alpha', 'Crystal Ball #alpha', alpha), ('ncb', 'Crystal Ball n', n_cb)]
    elif opts.model == 'emg_ka_kb':
        beta, step = par('emg_beta', '#beta', 'emg_beta'), par('emg_step', 'S', 'emg_step')
        one = ROOT.RooRealVar('one', '1', 1.)
        keep.append(one)

        def emg_line(name, title, mu, sg):  # both terms normalized to unit area
            emg = ROOT.RooFormulaVar(f'emg_{name}', 'exp((@0-@1)/(@3*@2)+0.5/(@3*@3))*TMath::Erfc((@0-@1)/(sqrt(2.)*@2)'
                                     '+1./(sqrt(2.)*@3))/(2*@3*@2)', ROOT.RooArgList(x, mu, sg, beta))
            shelf = ROOT.RooFormulaVar(f'shelf_{name}', 'TMath::Erfc((@0-@1)/(sqrt(2.)*@2))/(2*@2)', ROOT.RooArgList(x, mu, sg))
            keep.extend([emg, shelf])
            terms[name] = (emg, shelf)
            return ROOT.RooRealSumPdf(name, title, ROOT.RooArgList(emg, shelf), ROOT.RooArgList(one, step))
        ka, kb = emg_line('ka', 'K#alpha', mean, sigma), emg_line('kb', 'K#beta', mean_kb, sigma_kb)
        shape = [('beta', 'tail slope #beta [#sigma]', beta), ('step', 'shelf S', step)]
    else:
        ka = ROOT.RooGaussian('ka', 'K#alpha', x, mean, sigma)
        sigma_kb = ROOT.RooFormulaVar('sigma_kb_g', '@0*@1', ROOT.RooArgList(sigma, ratio))  # same relative width
        keep.append(sigma_kb)
        kb = ROOT.RooGaussian('kb', 'K#beta', x, mean_kb, sigma_kb)
    if opts.kb_ratio_free:
        shape.append(('kbratio', '#mu_{K#beta}/#mu_{K#alpha}', ratio))
    pdfs, yields = [ka], [n_ka]
    keep.append(ka)
    if opts.model != 'ka':
        n_kb = ROOT.RooRealVar('n_kb', 'N K#beta', 0.1 * n_tot, 0, n_tot)
        pdfs.append(kb)
        yields.append(n_kb)
        keep += [kb, n_kb]
    n_bkg = None
    if opts.background:
        c1 = ROOT.RooRealVar('c1', 'bkg slope', 0, -1, 1)
        bkg = ROOT.RooChebychev('bkg', 'background', x, ROOT.RooArgList(c1))
        n_bkg = ROOT.RooRealVar('n_bkg', 'N bkg', 0.2 * n_tot, 0, 2 * n_tot)
        pdfs.append(bkg)
        yields.append(n_bkg)
        keep += [c1, bkg, n_bkg]
    model = ROOT.RooAddPdf('model', 'Fe55', ROOT.RooArgList(*pdfs), ROOT.RooArgList(*yields))

    def fit():  # one retry from the previous result if Minuit did not converge
        for _ in range(2):
            r = model.fitTo(data, ROOT.RooFit.Extended(True), ROOT.RooFit.Save(True), ROOT.RooFit.PrintLevel(-1),
                            ROOT.RooFit.Minimizer('Minuit2', 'Migrad'), ROOT.RooFit.Strategy(opts.strategy))
            if r and r.status() == 0:
                break
        return r
    res = fit()
    if beta is not None and res and not beta.isConstant() and beta.getVal() - beta.getMin() < beta.getError():
        # tail not significant (symmetric peak): beta near its limit spoils the covariance, fix it at the limit
        beta.setVal(beta.getMin())
        beta.setConstant(True)
        res = fit()
    status = res.status() if res else -1
    cov_qual = res.covQual() if res else -1
    frame = x.frame()
    data.plotOn(frame, ROOT.RooFit.Name('data'))
    model.plotOn(frame, ROOT.RooFit.Name('model'))
    chi2_ndf = frame.chiSquare('model', 'data', res.floatParsFinal().getSize()) if res else np.nan
    peak, peak_err = mean.getVal(), mean.getError()
    if opts.model == 'emg_ka_kb' and res:  # the maximum of the line is below mu: it is the peak
        peak, peak_err = line_mode(x, ka, mean, sigma, res, model.getParameters(ROOT.RooArgSet(x)))
    ok = status == 0 and cov_qual >= 2 and 0 < peak_err < 0.1 * peak
    curves = line_curves(ROOT, x, h.GetBinWidth(1), lo, hi, model, list(zip(pdfs, yields)), terms, step)
    return dict(mean=peak, mean_err=peak_err, mu=mean.getVal(), mu_err=mean.getError(),
                sigma=sigma.getVal(), sigma_err=sigma.getError(), n_ka=n_ka.getVal(), status=status, cov_qual=cov_qual,
                shape=[(k, lab, v.getVal(), v.getError(), v.isConstant()) for k, lab, v in shape],
                n_bkg=n_bkg.getVal() if n_bkg else 0., n_bkg_err=n_bkg.getError() if n_bkg else 0.,
                chi2_ndf=chi2_ndf, ok=ok, fit_lo=lo, fit_hi=hi, curves=curves)


def line_curves(ROOT, x, bin_width, lo, hi, model, comps, terms, step, n=400):
    """Fitted curves in counts per bin over the fit window: total model, each line (and background) and, for
    emg_ka_kb, the two terms of each line: line * emg / (emg + S shelf) and line * S shelf / (emg + S shelf)."""
    xs = np.linspace(lo, hi, n)
    nset = ROOT.RooArgSet(x)
    total = []
    lines = {pdf.GetName(): dict(total=[], emg=[], shelf=[]) for pdf, _ in comps}
    n_tot = sum(y.getVal() for _, y in comps)
    for xv in xs:
        x.setVal(xv)
        total.append(n_tot * bin_width * model.getVal(nset))
        for pdf, y in comps:
            tot = y.getVal() * bin_width * pdf.getVal(nset)
            d = lines[pdf.GetName()]
            d['total'].append(tot)
            if pdf.GetName() in terms:
                e, sh = terms[pdf.GetName()][0].getVal(), step.getVal() * terms[pdf.GetName()][1].getVal()
                d['emg'].append(tot * e / (e + sh) if e + sh > 0 else 0.)
                d['shelf'].append(tot * sh / (e + sh) if e + sh > 0 else 0.)
    return dict(x=xs, model=np.array(total),
                lines={k: {t: np.array(v) for t, v in d.items() if v} for k, d in lines.items()})


def line_mode(x, pdf, mean, sigma, res, params, n_samples=200):
    """Maximum of the line shape pdf and its error, from n_samples parameter sets drawn from the fit covariance."""
    def mode():
        m, s = mean.getVal(), sigma.getVal()
        grid = np.linspace(m - 4 * s, m + s, 501)
        vals = np.empty_like(grid)
        for i, g in enumerate(grid):
            x.setVal(g)
            vals[i] = pdf.getVal()
        i = int(np.clip(np.argmax(vals), 1, len(grid) - 2))
        y0, y1, y2 = vals[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        return grid[i] + (0.5 * (y0 - y2) / den * (grid[1] - grid[0]) if den < 0 else 0.)
    best = {p.GetName(): p.getVal() for p in params}
    peak = mode()
    samples = []
    if res.covQual() >= 2:
        for _ in range(n_samples):
            for rp in res.randomizePars():
                p = params.find(rp.GetName())
                p.setVal(min(max(rp.getVal(), p.getMin()), p.getMax()))  # stay inside the parameter limits
            samples.append(mode())
    for p in params:
        p.setVal(best[p.GetName()])
    # robust spread: half of the central 68% interval (single samples near a limit can be far off)
    return peak, float(np.diff(np.percentile(samples, [16, 84]))[0] / 2) if samples else 0.


def fit_baseline(ROOT, name, values, n_iter=3, nsig=2.5):
    """Gaussian fit of a per-event baseline (mV), iterated in +-nsig sigma around the median so that a few
    corrupted events do not pull the mean."""
    v = values[np.isfinite(values)].astype(float)
    med = np.median(v)
    rob = max(1.4826 * np.median(np.abs(v - med)), 0.02)  # robust sigma from the median absolute deviation
    h = ROOT.TH1D(name, '', 200, med - 8 * rob, med + 8 * rob)
    h.SetDirectory(0)
    h.FillN(len(v), v, np.ones_like(v))
    f = ROOT.TF1(name + '_f', 'gaus', med - nsig * rob, med + nsig * rob)
    f.SetParameters(h.GetMaximum(), med, rob)
    for _ in range(n_iter):
        h.Fit(f, 'QNR')
        m, sg = f.GetParameter(1), abs(f.GetParameter(2))
        f.SetRange(m - nsig * sg, m + nsig * sg)
    r = h.Fit(f, 'QNRS')
    m, sg = f.GetParameter(1), abs(f.GetParameter(2))
    ok = int(r) == 0 and r.IsValid() and f.GetNDF() > 0 and 0 < sg < 8 * rob
    counts = np.array([h.GetBinContent(i) for i in range(h.GetNbinsX() + 2)])
    return dict(mean=m, mean_err=f.GetParError(1), sigma=sg, sigma_err=f.GetParError(2), ok=ok,
                chi2_ndf=f.GetChisquare() / max(f.GetNDF(), 1), n=len(v), outliers=float(np.mean(np.abs(v - m) > 5 * sg)),
                hist=dict(xmin=med - 8 * rob, xmax=med + 8 * rob, counts=counts),
                gaus=(f.GetParameter(0), m, sg), range=(m - nsig * sg, m + nsig * sg))
