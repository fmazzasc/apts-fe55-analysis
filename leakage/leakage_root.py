"""RooFit regression and ROOT canvas output for APTS leakage scans."""

import re
from collections import defaultdict
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.TH1.AddDirectory(False)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
NAMES = count()

COLORS = (ROOT.kBlue + 1, ROOT.kRed + 1, ROOT.kGreen + 2, ROOT.kMagenta + 1)
PIXELS = ((1, 1), (1, 2), (2, 1), (2, 2))


def fit_variable(name, value, bounds=None, fixed=False):
    variable = ROOT.RooRealVar(name, name, float(value), *map(float, bounds or ()))
    variable.setConstant(fixed)
    if not fixed:
        variable.setError(max(0.001, 0.01 * abs(value)))
    return variable


def require_fit(result):
    if not result or result.status() != 0 or result.covQual() < 2 or not np.isfinite(result.minNll()):
        status = result.status() if result else "missing"
        raise ValueError(f"RooFit did not converge with a usable covariance (status {status})")
    return result


def chi2_fit(model, predictor, x, y, error):
    observed = ROOT.RooRealVar("measured", "Measured response", 0.0)
    columns = ROOT.RooArgSet(predictor, observed)
    data = ROOT.RooDataSet("points", "Measured X and Y", columns,
                           StoreError=ROOT.RooArgSet(observed))
    for xv, yv, uncertainty in zip(x, y, np.ones(len(x)) if error is None else error):
        predictor.setVal(float(xv))
        observed.setVal(float(yv))
        observed.setError(float(uncertainty))
        data.add(columns)

    # The positional C++ overload avoids a PyROOT wrapper dispatch issue with RooDataSet.
    call = getattr(model, "_chi2FitTo", model.chi2FitTo)
    result = call(data, ROOT.RooFit.YVar(observed), ROOT.RooFit.Save(),
                  ROOT.RooFit.PrintLevel(-1), ROOT.RooFit.Minimizer("Minuit2", "Migrad"))
    if result:
        ROOT.SetOwnership(result, True)
    return require_fit(result)


def fit_formula(x, y, error, formula, parameters):
    predictor = ROOT.RooRealVar("x", "Predictor", 0.0)
    expression = re.sub(r"\bx\b", "@0", formula)
    expression = re.sub(r"\[(\d+)\]", lambda match: f"@{int(match[1]) + 1}", expression)
    name = f"fit_{next(NAMES)}"
    model = ROOT.RooFormulaVar(name, expression, ROOT.RooArgList(predictor, *parameters))
    result = chi2_fit(model, predictor, x, y, error)
    curve = ROOT.TF1(name, formula, float(min(x)), float(max(x)))
    curve.AddToGlobalList(False)
    curve.SetParameters(*(parameter.getVal() for parameter in parameters))
    for index, parameter in enumerate(parameters):
        curve.SetParName(index, parameter.GetName())
        curve.SetParError(index, parameter.getError())
    curve.SetChisquare(result.minNll())
    curve.SetNDF(len(x) - result.floatParsFinal().getSize())
    return curve


@contextmanager
def root_file(path):
    """Replace this scan's output only after successfully writing it."""
    if path.suffix.lower() != ".root":
        raise ValueError("--output must be a .root file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".root", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        file = ROOT.TFile.Open(str(partial), "RECREATE")
        if not file or file.IsZombie():
            raise OSError(f"Cannot open ROOT file {path}")
        try:
            yield file
        finally:
            file.Close()
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def canvas_name(row, prefix):
    def number(value):
        return f"{value:g}".replace("-", "m").replace(".", "p")

    return (f'{prefix}_vbb_{number(row["vbb_v"])}_temp_{number(row["temp_set_c"])}'
            f'_vreset_{number(row["vreset_mv"])}_ireset_{number(row["ireset_ua"])}'
            f'_pixel_{row["row"]}{row["col"]}_{row["run"]}')


def histogram(name, title, x, y, error=None):
    x = np.asarray(x, dtype=np.float64)
    middle = (x[:-1] + x[1:]) / 2
    edges = np.r_[2 * x[0] - middle[0], middle, 2 * x[-1] - middle[-1]]
    hist = ROOT.TH1D(name, title, len(x), edges)
    hist.SetDirectory(0)
    uncertainties = np.zeros(len(x)) if error is None else error
    for index, (value, uncertainty) in enumerate(zip(y, uncertainties), 1):
        hist.SetBinContent(index, float(value))
        hist.SetBinError(index, float(uncertainty))
    return hist


def draw_fit(directory, name, title, data, curve, *, data_label, curve_label, draw_option, legend_bounds):
    data.SetLineColor(ROOT.kBlue + 1)
    data.SetMarkerColor(ROOT.kBlue + 1)
    data.SetMarkerStyle(20)
    data.SetMarkerSize(0.65)
    canvas = ROOT.TCanvas(name, title, 1050, 650)
    canvas.SetLeftMargin(0.13)
    canvas.SetGrid()
    data.Draw(draw_option)
    curve.SetLineColor(ROOT.kRed + 1)
    curve.SetLineWidth(2)
    curve.Draw("L SAME" if curve.InheritsFrom("TGraph") else "SAME")
    legend = ROOT.TLegend(*legend_bounds)
    legend.SetBorderSize(0)
    legend.AddEntry(data, data_label, "lep")
    legend.AddEntry(curve, curve_label, "l")
    legend.Draw()
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()


def overlay(directory, name, title, x, y, error, curve, xlabel, ylabel, *,
            histogram_name, x_range=None, curve_label="Fit", data_label="Mean data",
            legend_bounds=(0.65, 0.19, 0.89, 0.31)):
    hist = histogram(histogram_name, f"{title};{xlabel};{ylabel}", x, y, error)
    if x_range:
        hist.GetXaxis().SetRangeUser(*x_range)
    draw_fit(directory, name, title, hist, curve, data_label=data_label, curve_label=curve_label,
             draw_option="E1", legend_bounds=legend_bounds)


def point_overlay(directory, name, title, x, y, error, curve, xlabel, ylabel, *,
                  curve_label="Fit"):
    x, y, error = (np.asarray(values, dtype=np.float64) for values in (x, y, error))
    graph = ROOT.TGraphErrors(len(x), x, y, np.zeros(len(x)), error)
    graph.SetName("pretrigger_baseline")
    graph.SetTitle(f"{title};{xlabel};{ylabel}")
    draw_fit(directory, name, title, graph, curve, data_label="Pretrigger mean",
             curve_label=curve_label, draw_option="AP", legend_bounds=(0.65, 0.71, 0.89, 0.87))


def baseline_event_canvas(directory, name, title, series):
    """Overlay a least-squares drift fit on each pixel's event baselines."""
    canvas = ROOT.TCanvas(name, title, 1200, 850)
    canvas.Divide(2, 2)
    objects = []  # Keep the drawn PyROOT objects alive until the canvas is written.
    for panel, (pixel, (event, baseline)) in enumerate(series.items(), 1):
        pad = canvas.cd(panel)
        pad.SetGrid()
        pad.SetLeftMargin(0.16)
        pad.SetBottomMargin(0.13)
        event, baseline = (np.ascontiguousarray(values, dtype=np.float64)
                           for values in (event, baseline))
        x0, y0 = event.mean(), baseline.mean()
        centered = event - x0
        slope = np.dot(centered, baseline - y0) / np.dot(centered, centered)
        first, last = float(event.min()), float(event.max())

        pixel_id = f"{pixel[0]}{pixel[1]}"
        graph = ROOT.TGraph(len(event), event, baseline)
        graph.SetName(f"baseline_pixel_{pixel_id}")
        graph.SetTitle(f"Pixel ({pixel[0]}, {pixel[1]});Event number;Baseline ADC (counts)")
        graph.SetMarkerStyle(7)
        graph.SetMarkerColor(ROOT.kBlue + 1)
        graph.Draw("AP")
        graph.GetYaxis().SetTitleOffset(1.5)

        curve = ROOT.TF1(f"linear_drift_pixel_{pixel_id}", "[0]+[1]*x", first, last)
        curve.AddToGlobalList(False)
        curve.SetParNames("Intercept ADC", "ADC per event")
        curve.SetParameters(float(y0 - slope * x0), float(slope))
        curve.SetLineColor(ROOT.kRed + 1)
        curve.SetLineWidth(2)
        curve.Draw("SAME")

        legend = ROOT.TLegend(0.19, 0.79, 0.65, 0.90)
        legend.SetBorderSize(0)
        legend.AddEntry(curve, f"Linear fit, #Delta = {slope * (last - first):+.2f} ADC", "l")
        legend.Draw()
        objects.extend((graph, curve, legend))
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()


def fit_baseline_distribution(samples, pixel):
    """Fit a Gaussian to all event baselines with a binned Poisson likelihood."""
    sigma = float(samples.std(ddof=1))
    if not sigma > 0:
        raise ValueError("The baseline distribution has zero width")
    n_bins = int(np.clip(np.ceil(np.sqrt(len(samples))), 20, 80))
    counts, edges = np.histogram(samples, bins=n_bins)
    pixel_id = f"{pixel[0]}{pixel[1]}"
    hist = ROOT.TH1D(f"baseline_adc_pixel_{pixel_id}",
                     f"Pixel ({pixel[0]}, {pixel[1]});Baseline ADC (counts);Events",
                     n_bins, edges)
    for index, count in enumerate(counts, 1):
        hist.SetBinContent(index, int(count))
    hist.SetEntries(len(samples))

    curve = ROOT.TF1(f"gaussian_fit_pixel_{pixel_id}", "gaus", edges[0], edges[-1])
    curve.AddToGlobalList(False)
    width = edges[1] - edges[0]
    curve.SetParameters(float(counts.max()), float(samples.mean()), sigma)
    curve.SetParLimits(0, 0, len(samples))
    curve.SetParLimits(2, width / 10, edges[-1] - edges[0])
    result = hist.Fit(curve, "LQSNIR")
    mean, error = curve.GetParameter(1), curve.GetParError(1)
    if int(result) != 0 or result.CovMatrixStatus() < 2 or not np.isfinite((mean, error)).all() or error <= 0:
        raise ValueError(f"Gaussian fit failed for pixel {pixel} (ROOT status {int(result)})")

    # Pool sparse tails before evaluating Pearson's chi-square statistic.
    expected = np.array([curve.Integral(left, right) / width for left, right in zip(edges[:-1], edges[1:])])
    core = np.flatnonzero(expected >= 5)
    probability = None
    if len(core) > 3:
        starts = np.r_[0, core[1:]]
        pooled_counts = np.add.reduceat(counts, starts)
        pooled_expected = np.add.reduceat(expected, starts)
        chi_square = float(np.sum((pooled_counts - pooled_expected) ** 2 / pooled_expected))
        dof = len(core) - 3
        curve.SetChisquare(chi_square)
        curve.SetNDF(dof)
        probability = float(ROOT.TMath.Prob(chi_square, dof))
    else:
        curve.SetNDF(0)
    return hist, curve, probability


def baseline_distribution_canvas(directory, name, title, series):
    canvas = ROOT.TCanvas(name, title, 1200, 850)
    canvas.Divide(2, 2)
    legends = []
    for panel, (hist, curve, probability) in enumerate(series.values(), 1):
        pad = canvas.cd(panel)
        pad.SetGrid()
        pad.SetLeftMargin(0.13)
        pad.SetBottomMargin(0.13)
        hist.SetLineColor(ROOT.kBlue + 1)
        hist.SetMinimum(0)
        hist.SetMaximum(1.28 * hist.GetMaximum())
        hist.Draw("HIST")
        curve.SetLineColor(ROOT.kRed + 1)
        curve.SetLineWidth(2)
        curve.Draw("SAME")
        legend = ROOT.TLegend(0.48, 0.73, 0.89, 0.90)
        legend.SetBorderSize(0)
        legend.AddEntry(curve, "Gaussian fit", "l")
        legend.AddEntry("", f"Mean {curve.GetParameter(1):.2f} #pm {curve.GetParError(1):.2f} ADC", "")
        verdict = f"Shape p = {probability:.2g}" if probability is not None else "Shape p unavailable"
        legend.AddEntry("", f"#sigma = {curve.GetParameter(2):.2f} ADC, {verdict}", "")
        legend.Draw()
        legends.append(legend)
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()


def baseline_halves_canvas(directory, name, title, series):
    """Compare chronological halves using shared histogram bins and block mean errors."""
    canvas = ROOT.TCanvas(name, title, 1200, 850)
    canvas.Divide(2, 2)
    comparisons = []
    objects = []  # Hold the plotted objects until the canvas is written.
    for panel, (pixel, (event, adc)) in enumerate(series.items(), 1):
        adc = adc[np.argsort(event)]
        first, second = np.array_split(adc, 2)
        if min(len(first), len(second)) < 2:
            raise ValueError(f"Need at least four events to compare halves for pixel {pixel}")
        means = [float(half.mean()) for half in (first, second)]
        uncertainty = []
        for half in (first, second):
            blocks = np.array_split(half, max(2, len(half) // 250))
            block_means = np.array([block.mean() for block in blocks])
            uncertainty.append(block_means.std(ddof=1) / np.sqrt(len(blocks)))
        delta = means[1] - means[0]
        error = float(np.hypot(*uncertainty))
        width = min(len(first), 250)
        edge_delta = float(adc[-width:].mean() - adc[:width].mean())
        comparisons.append((delta, error, edge_delta))

        pad = canvas.cd(panel)
        pad.SetGrid()
        pad.SetLeftMargin(0.13)
        pad.SetBottomMargin(0.13)
        pixel_id = f"{pixel[0]}{pixel[1]}"
        n_bins = int(np.clip(np.ceil(np.sqrt(len(adc))), 20, 80))
        edges = np.histogram_bin_edges(adc, bins=n_bins)
        shapes = []
        for label, half, color in (("first", first, ROOT.kBlue + 1), ("second", second, ROOT.kRed + 1)):
            hist = ROOT.TH1D(f"{label}_half_pixel_{pixel_id}",
                             f"Pixel ({pixel[0]}, {pixel[1]});Baseline ADC (counts);Events",
                             n_bins, edges)
            for index, count in enumerate(np.histogram(half, bins=edges)[0], 1):
                hist.SetBinContent(index, int(count))
            hist.SetEntries(len(half))
            hist.SetLineColor(color)
            hist.SetLineWidth(2)
            shapes.append(hist)
        ymax = max(hist.GetMaximum() for hist in shapes)
        shapes[0].SetMinimum(0)
        shapes[0].SetMaximum(1.44 * ymax)
        shapes[0].Draw("HIST")
        shapes[1].Draw("HIST SAME")
        lines = []
        legend = ROOT.TLegend(0.44, 0.69, 0.89, 0.90)
        legend.SetBorderSize(0)
        for label, hist, mean in zip(("First", "Second"), shapes, means):
            mean_line = ROOT.TLine(mean, 0, mean, 1.02 * ymax)
            mean_line.SetLineColor(hist.GetLineColor())
            mean_line.SetLineStyle(2)
            mean_line.Draw()
            lines.append(mean_line)
            legend.AddEntry(hist, f"{label} {int(hist.GetEntries())}: mean {mean:.2f} ADC", "l")
        legend.AddEntry("", f"#Delta (second-first) = {delta:+.2f} #pm {error:.2f} ADC", "")
        legend.Draw()
        objects.extend((*shapes, *lines, legend))
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()
    return comparisons


def waveform_overlay(directory, name, title, traces):
    """Draw calibrated mean waveforms as unstacked histograms."""
    canvas = ROOT.TCanvas(name, title, 1050, 650)
    canvas.SetLeftMargin(0.13)
    canvas.SetGrid()
    many = len(traces) > len(COLORS)
    if many:
        canvas.SetRightMargin(0.33)
    histogram_title = f"{title};Time from trigger (#mus);Baseline-subtracted voltage (mV)"
    right_edge = max(end for _, _, _, end in traces) + 2
    visible = [mean[(time >= -1) & (time <= right_edge)] for _, time, mean, _ in traces]
    low = min(data.min() for data in visible)
    high = max(data.max() for data in visible)
    padding = max(1, 0.06 * (high - low))
    bounds = (0.69, 0.18, 0.98, 0.89) if many else (0.64, 0.18, 0.89, 0.21 + 0.048 * len(traces))
    legend = ROOT.TLegend(*bounds)
    legend.SetBorderSize(0)
    legend.SetTextSize(0.022 if many else 0.027)
    histograms = []
    for index, (label, time, mean, _) in enumerate(traces):
        hist = histogram(f"mean_{index}", histogram_title, time, mean)
        hist.SetLineColor(COLORS[index % len(COLORS)])
        hist.SetLineStyle(1 + index // len(COLORS))
        hist.SetLineWidth(2)
        hist.GetXaxis().SetRangeUser(-1, right_edge)
        hist.SetMinimum(low - padding)
        hist.SetMaximum(high + padding)
        hist.Draw("HIST SAME" if index else "HIST")
        legend.AddEntry(hist, label, "l")
        histograms.append(hist)
    legend.Draw()
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()


def temperature_canvases(directory, rows, quantity, error_name, ylabel, *, nominal=False, by_ireset=False):
    groups = defaultdict(list)
    for row in rows:
        if np.isfinite(row[quantity]):
            biases = tuple(row[key] for key in ("ibiasn_ua", "ibiasp_ua", "ibias3_ua", "ibias4_ua", "mux_sel"))
            key = (row["chip"], row["vbb_v"], row["vreset_mv"], row.get("vh_mv"), biases,
                   row["ireset_ua"] if by_ireset else None)
            groups[key].append(row)
    x_key = "temp_set_c" if nominal else "temp_copper_c"
    xlabel = "Temperature setpoint (#circC)" if nominal else "Copper-plate temperature (#circC)"
    for index, ((chip, vbb, vreset, vh, _, ireset), points) in enumerate(sorted(groups.items())):
        voltages = f"VBB {vbb:g} V, Vreset {vreset:g} mV"
        suffix = f", VH {vh:g} mV" if vh is not None else ""
        name = f"vbb_{vbb:g}_vreset_{vreset:g}"
        if by_ireset:
            suffix += f", Ireset {ireset:g} #muA"
            name += f"_ireset_{ireset:g}"
        name = f"{name}_{index:02d}".replace(".", "p")
        title = f"{chip} | {voltages}{suffix}"
        canvas = ROOT.TCanvas(name, title, 950, 620)
        canvas.SetLeftMargin(0.13)
        canvas.SetGrid()
        multigraph = ROOT.TMultiGraph()
        multigraph.SetTitle(f"{title};{xlabel};{ylabel}")
        legend = ROOT.TLegend(0.15, 0.66, 0.40, 0.88)
        legend.SetBorderSize(0)
        for pixel, color in zip(PIXELS, COLORS):
            series = sorted((row for row in points if (row["row"], row["col"]) == pixel),
                            key=lambda row: row[x_key])
            if not series:
                continue
            x = np.array([row[x_key] for row in series], dtype=np.float64)
            y = np.array([row[quantity] for row in series], dtype=np.float64)
            errors = np.array([row.get(error_name, 0) for row in series], dtype=np.float64)
            graph = ROOT.TGraphErrors(len(x), x, y, np.zeros(len(x)), errors)
            graph.SetMarkerStyle(24 if all(row.get("n_currents") == 2 for row in series) else 20)
            graph.SetMarkerColor(color)
            graph.SetLineColor(color)
            if any(row.get("transferred_gain") for row in series):
                # Keep the full six-point series in one graph and mark transferred points separately.
                multigraph.Add(graph, "L")
                ROOT.SetOwnership(graph, False)
                for transferred, marker in ((False, 20), (True, 24)):
                    keep = np.array([bool(row.get("transferred_gain")) == transferred for row in series])
                    if keep.any():
                        markers = ROOT.TGraphErrors(int(keep.sum()), x[keep], y[keep],
                                                    np.zeros(keep.sum()), errors[keep])
                        markers.SetMarkerStyle(marker)
                        markers.SetMarkerColor(color)
                        markers.SetLineColor(color)
                        multigraph.Add(markers, "P")
                        ROOT.SetOwnership(markers, False)
            else:
                multigraph.Add(graph, "P")
                ROOT.SetOwnership(graph, False)
            legend.AddEntry(graph, f"Pixel ({pixel[0]}, {pixel[1]})", "lep")
        if any(row.get("transferred_gain") for row in points):
            legend.AddEntry("", "Open markers: gain from other temperatures", "")
        multigraph.Draw("A")
        legend.Draw()
        canvas.Update()
        directory.WriteTObject(canvas, name)
        canvas.Close()



def effective_current_canvases(directory, groups, fits, minimum_current):
    configurations = defaultdict(list)
    for group, points in groups.items():
        settings, pixel, vh = group
        chip, vbb, nominal, vreset, *biases = settings
        configurations[(chip, vbb, vreset, vh, tuple(biases))].append((nominal, pixel, points, fits.get(group)))

    colors = COLORS + (ROOT.kOrange + 7, ROOT.kAzure + 7)
    markers = (20, 21, 22, 23, 33, 34)
    for index, ((chip, vbb, vreset, vh, _), series) in enumerate(sorted(configurations.items())):
        title = f"{chip} | VBB {vbb:g} V, Vreset {vreset:g} mV, VH {vh:g} mV"
        name = f"vbb_{vbb:g}_vreset_{vreset:g}_vh_{vh:g}_{index:02d}".replace(".", "p")
        canvas = ROOT.TCanvas(name, title, 1370, 940)
        canvas.Divide(2, 2)
        objects = []
        temperatures = defaultdict(list)
        for nominal, _, points, _ in series:
            temperatures[nominal].extend(point["temp_copper_c"] for point in points)
        steps = sorted(temperatures)
        for panel, pixel in enumerate(PIXELS, 1):
            selected = sorted((nominal, points, fit) for nominal, p, points, fit in series if p == pixel)
            if not selected:
                continue
            pad = canvas.cd(panel)
            pad.SetGrid()
            pad.SetLeftMargin(0.13)
            pad.SetBottomMargin(0.13)
            graph = ROOT.TMultiGraph()
            graph.SetTitle(f"Pixel ({pixel[0]}, {pixel[1]}), VBB {vbb:g} V;"
                           "Programmed I_{reset} (#muA DAC);I_{eff} (pA)")
            legend = ROOT.TLegend(0.15, 0.56, 0.47, 0.90)
            legend.SetBorderSize(0)
            legend.SetTextSize(0.033)
            lines = []
            for nominal, points, fit in selected:
                step = steps.index(nominal)
                color = colors[step % len(colors)]
                points = sorted(points, key=lambda point: point["ireset_ua"])
                x, y, error = (
                    np.array([point[key] for point in points], dtype=np.float64)
                    for key in ("ireset_ua", "ieff_pa", "ieff_err_pa")
                )
                measured = ROOT.TGraphErrors(len(x), x, y, np.zeros(len(x)), error)
                measured.SetName(f"temperature_{step:02d}")
                measured.SetMarkerStyle(markers[step % len(markers)])
                measured.SetMarkerSize(0.75)
                measured.SetMarkerColor(color)
                measured.SetLineColor(color)
                graph.Add(measured, "P")
                ROOT.SetOwnership(measured, False)
                legend.AddEntry(measured, f"{np.mean(temperatures[nominal]):.2f} #circC", "lep")
                if fit is not None:
                    lo, hi = fit["fit_ireset_range_ua"]
                    slope, offset = fit["mirror_pa_per_ua"], -fit["ileak_pa"]
                    line = ROOT.TLine(lo, slope * lo + offset, hi, slope * hi + offset)
                    line.SetLineColor(color)
                    line.SetLineWidth(2)
                    lines.append(line)
            graph.Draw("A")
            pad.Update()
            if graph.GetYaxis().GetXmin() <= minimum_current <= graph.GetYaxis().GetXmax():
                cut = ROOT.TLine(graph.GetXaxis().GetXmin(), minimum_current,
                                 graph.GetXaxis().GetXmax(), minimum_current)
                cut.SetLineColor(ROOT.kGray + 2)
                cut.SetLineStyle(2)
                cut.Draw()
                legend.AddEntry(cut, f"{minimum_current:g} pA fit cut", "l")
                objects.append(cut)
            for line in lines:
                line.Draw()
            legend.Draw()
            objects.extend((graph, legend, *lines))
        canvas.Update()
        directory.WriteTObject(canvas, name)
        canvas.Close()
