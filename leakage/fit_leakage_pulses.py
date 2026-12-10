#!/usr/bin/env python3
"""Calibrate with Fe-55 and estimate leakage from pulse recovery."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import ROOT

from leakage_common import (
    CENTRAL_PIXELS, ELEMENTARY_CHARGE, CopperTemperatures, calibrated_pulses,
    common_parser, results_path, scans, settings_fields, temperature_fields, thermal_mv,
)
from leakage_root import (
    canvas_name, chi2_fit, fit_formula, fit_variable, overlay, require_fit,
    effective_current_canvases, root_file, temperature_canvases, waveform_overlay,
)

FE55_CHARGE_FC = 1640 * ELEMENTARY_CHARGE * 1e15


def fe55_peak(sample, reference_mv, width_mv):
    """Fit the Fe-55 K-alpha window with a Gaussian and linear Chebychev background."""
    half_window = max(7, min(3 * width_mv, 0.075 * reference_mv))
    low, high = reference_mv - half_window, reference_mv + half_window
    counts, edges = np.histogram(sample, bins=32, range=(low, high))
    total = int(counts.sum())
    if total < 100:
        raise ValueError("Too few Fe-55 entries near K-alpha")

    histogram = ROOT.TH1D("seed", "Fe-55 K#alpha", len(counts), low, high)
    for index, count in enumerate(counts, 1):
        histogram.SetBinContent(index, int(count))
    histogram.SetEntries(total)
    voltage = ROOT.RooRealVar("seed_mv", "Seed voltage (mV)", low, high)
    data = ROOT.RooDataHist("spectrum", "Fe-55 seed spectrum", ROOT.RooArgList(voltage), histogram)

    mean = fit_variable("ka_mv", reference_mv,
                        (reference_mv - half_window / 2, reference_mv + half_window / 2))
    width = fit_variable("width_mv", half_window / 3,
                         (max(0.3, (high - low) / len(counts)), half_window * 0.7))
    coefficient = fit_variable("background_slope", 0, (-0.99, 0.99))
    signal = ROOT.RooGaussian("signal", "K-alpha peak", voltage, mean, width)
    background = ROOT.RooChebychev("background", "Local continuum", voltage, ROOT.RooArgList(coefficient))
    estimated_background = np.clip(np.median(counts[[0, 1, -2, -1]]) * len(counts), 1, 0.9 * total)
    n_signal = fit_variable("signal_events", total - estimated_background, (0, 2 * total))
    n_background = fit_variable("background_events", estimated_background, (0, 2 * total))
    model = ROOT.RooAddPdf("fe55", "Gaussian and background", ROOT.RooArgList(signal, background),
                           ROOT.RooArgList(n_signal, n_background))
    require_fit(model.fitTo(data, Extended=True, Save=True, PrintLevel=-1))
    center, error = mean.getVal(), mean.getError()
    if not 0 < error < half_window / 4 or n_signal.getVal() < 5 * n_signal.getError():
        raise ValueError("Fe-55 K-alpha peak is unresolved")
    x = np.linspace(low, high, 301)
    normalization = ROOT.RooArgSet(voltage)
    scale = (n_signal.getVal() + n_background.getVal()) * (high - low) / len(counts)
    y = np.empty_like(x)
    for index, position in enumerate(x):
        voltage.setVal(position)
        y[index] = scale * model.getVal(normalization)
    curve = ROOT.TGraph(len(x), x, y)
    curve.SetName("gaussian_plus_chebychev")
    return center, error, (edges[:-1] + edges[1:]) / 2, counts, curve


def capacitance_setting(settings):
    # Keep chip, VBB, Vreset, front-end biases and mux when transferring across temperature.
    return settings[:2] + settings[3:]


def capacitances(args, diagnostics):
    source_chip = args.source_chip_dir or args.chip_dir
    directory = args.source_results or results_path(source_chip, "source")
    by_pixel = defaultdict(list)
    temperatures = CopperTemperatures(source_chip)
    target_settings = None
    if args.source_chip_dir is not None:
        target_settings = {
            capacitance_setting(scan.settings)
            for scan in scans(args.chip_dir / "vh_scan", "vh_scan_*.json")
        }
    for source in scans(directory, "results_apts_source_*.json"):
        if target_settings is not None and capacitance_setting(source.settings) not in target_settings:
            continue
        stem = source.path.stem.removeprefix("results_")
        clusters = source.path.parent.parent / f"return_dict_cluster_{stem}.npz"
        if source.meta.get("Unit") != "mV" or not clusters.is_file():
            raise ValueError(f"Expected voltage-calibrated Fe-55 results and cluster NPZ for {source.path}")
        reference = float(source.meta["seed_1640"])
        width = float(source.meta["sgm_seed_1640"])
        if not (np.isfinite(reference) and reference > 0 and np.isfinite(width) and width > 0):
            raise ValueError(f"Invalid Fe-55 K-alpha reference in {source.path}")
        with np.load(clusters) as data:
            seed = data["seed"]
            seed_index = data["seed_index"]
        try:
            temperature_label = f'copper {temperatures.read(source, "source_scan"):.2f} #circC'
        except ValueError:
            temperature_label = f'temperature setpoint {source.settings[2]:g} #circC'
        for pixel in CENTRAL_PIXELS:
            sample = seed[np.all(seed_index == pixel, axis=1) & np.isfinite(seed)]
            try:
                peak, error, centers, counts, curve = fe55_peak(sample, reference, width)
            except ValueError as reason:
                print(f"Skipping Fe-55 fit for {source.path.name}, pixel {pixel}: {reason}")
                continue
            capacitance = 1000 * FE55_CHARGE_FC / peak
            by_pixel[source.settings, pixel].append((capacitance, capacitance * error / peak))
            row = dict(settings_fields(source.settings, pixel), ireset_ua=source.current, run=source.run)
            title = (f'{row["chip"]} | pixel ({pixel[0]},{pixel[1]}), VBB {row["vbb_v"]:g} V, '
                     f'Vreset {row["vreset_mv"]:g} mV, Ireset {source.current:g} #muA, '
                     f'{temperature_label}')
            overlay(diagnostics, canvas_name(row, "fe55"), title, centers, counts,
                    np.sqrt(counts), curve, "Seed voltage (mV)", "Events per bin",
                    histogram_name="fe55_seed", data_label="Fe-55 data",
                    curve_label="Gaussian + Chebychev", legend_bounds=(0.64, 0.73, 0.89, 0.86))

    combined = {}
    for setting, measurements in by_pixel.items():
        values, errors = np.asarray(measurements).T
        spread = values.std(ddof=1) if len(values) > 1 else 0
        combined[setting] = values.mean(), np.hypot(np.linalg.norm(errors) / len(values), spread)
    print(f"Calibrated capacitance from {sum(map(len, by_pixel.values()))} Fe-55 peaks in {directory}")
    if target_settings is None:
        return combined

    anchors = defaultdict(list)
    for (settings, pixel), measurement in combined.items():
        anchors[capacitance_setting(settings), pixel].append(measurement)

    transferred = {}
    for settings in sorted(target_settings):
        for pixel in CENTRAL_PIXELS:
            key = settings, pixel
            if key not in anchors:
                raise ValueError(f"No matching external Fe-55 calibration for pixel {pixel}, settings {settings}")
            values, errors = np.asarray(anchors[key]).T
            spread = values.std(ddof=1) if len(values) > 1 else 0
            # These source scans share calibration systematics. Keep the typical scale
            # uncertainty across setpoints and add the observed temperature spread.
            error = np.hypot(np.sqrt(np.mean(errors ** 2)), spread)
            transferred[key] = values.mean(), error
            print(f"External Fe-55 capacitance, pixel {pixel}, VBB={settings[1]:g} V: "
                  f"{values.mean():.4f} +/- {error:.4f} fF ({len(values)} temperature steps)")
    return transferred


def mean_waveform(traces, n_before, dt_us, calibration):
    baseline = calibration.to_mv(traces[:, :n_before - 4].mean(axis=1))
    signal = calibration.to_mv(traces) - baseline[:, None]
    if not np.isfinite(signal).all():
        raise ValueError("Pulse samples are outside the gain calibration")
    time = (np.arange(signal.shape[1]) - n_before) * dt_us
    mean = signal.mean(axis=0)
    sem = np.maximum(signal.std(axis=0, ddof=1) / np.sqrt(len(traces)), 0.02)
    return time, mean, sem


def fit_recovery(time, mean, sem, n_before, capacitance_ff, voltage_mv):
    minimum = n_before + int(np.argmin(mean[n_before:n_before + 10]))
    depth = -mean[minimum]
    if depth < 8:
        raise ValueError("Pulse amplitude is below 8 mV")
    start = minimum + 2
    near_baseline = np.flatnonzero(mean[start:] >= -max(2.0, 0.05 * depth))
    stop = start + int(near_baseline[0]) + 1 if near_baseline.size else len(mean)
    if stop - start < 5:
        raise ValueError("Fewer than five recovery frames before reaching the baseline")

    use = slice(start, stop)
    slope = max(1, (mean[start + 2] - mean[start]) / (time[start + 2] - time[start]))
    # pA * µs / fF = mV. The stable form evaluates log(1 + exp(exponent)).
    exponent = f"(-[0]*(x-[1])/({capacitance_ff * voltage_mv:.16g}))"
    formula = f"-({voltage_mv:.16g})*(TMath::Max(0.,{exponent})+log(1+exp(-abs({exponent}))))"
    curve = fit_formula(time[use], mean[use], sem[use], formula, [
        fit_variable("ieff_pa", capacitance_ff * slope, (0, 10000)),
        fit_variable("t0_us", time[start] - mean[start] / slope),
    ])
    current = curve.GetParameter(0)
    chi2_red = curve.GetChisquare() / curve.GetNDF()
    error = curve.GetParError(0) * np.sqrt(max(1, chi2_red))
    if not (np.isfinite(current) and np.isfinite(error) and error > 0):
        raise ValueError("Unresolved pulse recovery fit")
    return current, error, curve


def fit_currents(points, min_ieff, min_currents):
    points = [point for point in points if point["ieff_pa"] >= min_ieff]
    n_currents = len({point["ireset_ua"] for point in points})
    if n_currents < min_currents:
        return None
    currents = np.array([point["ireset_ua"] for point in points])
    effective = np.array([point["ieff_pa"] for point in points])
    errors = np.array([point["ieff_err_pa"] for point in points])
    low, high = currents.min(), currents.max()
    low_current = effective[currents == low].mean()
    slope_start = (effective[currents == high].mean() - low_current) / (high - low)
    predictor = ROOT.RooRealVar("ireset_ua", "Programmed reset current", float(low), float(high))
    slope = fit_variable("mirror_pa_per_ua", slope_start)
    intercept = fit_variable("intercept_pa", low_current - slope_start * low)
    line = ROOT.RooPolyVar("current_line", "Effective current versus programmed reset current",
                           predictor, ROOT.RooArgList(intercept, slope))
    outcome = chi2_fit(line, predictor, currents, effective, errors)
    leakage = -intercept.getVal()
    dof = len(points) - 2
    statistical_error = intercept.getError() * (np.sqrt(max(1, outcome.minNll() / dof)) if dof else 1)
    cap_scale = points[0]["capacitance_err_ff"] / points[0]["capacitance_ff"]
    return dict(temperature_fields(points), ileak_pa=leakage,
                ileak_err_pa=np.hypot(statistical_error, leakage * cap_scale), n_currents=n_currents,
                mirror_pa_per_ua=slope.getVal(), fit_ireset_range_ua=(low, high))


def pulse_qa(directory, waveforms, *, fixed_temperature):
    groups = defaultdict(list)
    for row, time, mean, end in waveforms:
        fixed_value = row["temp_set_c"] if fixed_temperature else row["ireset_ua"]
        settings = ("chip", "vbb_v", "vreset_mv", "vh_mv", "row", "col",
                    "ibiasn_ua", "ibiasp_ua", "ibias3_ua", "ibias4_ua", "mux_sel")
        groups[tuple(row[key] for key in settings) + (fixed_value,)].append((row, time, mean, end))

    varying = "ireset_ua" if fixed_temperature else "temp_set_c"
    for index, (key, records) in enumerate(sorted(groups.items())):
        if len({row[varying] for row, *_ in records}) < 2:
            continue
        chip, vbb, vreset, vh, pixel_row, pixel_col, *_, fixed = key
        traces = []
        records.sort(key=lambda record: (record[0][varying], record[0]["temp_copper_c"], record[0]["run"]))
        for row, time, mean, end in records:
            copper = f'{row["temp_copper_c"]:.2f} #circC'
            label = f'Ireset {row["ireset_ua"]:g} #muA, {copper}' if fixed_temperature else copper
            traces.append((label, time, mean, end))
        if fixed_temperature:
            condition = f"Temperature setpoint {fixed:g} #circC"
            prefix = "temp"
        else:
            condition = f"Ireset {fixed:g} #muA"
            prefix = "ireset"
        title = (f"{chip} | pixel ({pixel_row},{pixel_col}), VBB {vbb:g} V, Vreset {vreset:g} mV, "
                 f"VH {vh:g} mV | {condition}")
        name = (f"vbb_{vbb:g}_vreset_{vreset:g}_vh_{vh:g}_pixel_{pixel_row}{pixel_col}"
                f"_{prefix}_{fixed:g}_{index:03d}").replace(".", "p")
        waveform_overlay(directory, name, title, traces)


def analyze(args, output):
    source_data = capacitances(args, output.mkdir("fe55_fits"))
    groups = defaultdict(list)
    waveforms = []
    recovery = output.mkdir("recovery_fits")
    for group, row, scan, calibration, traces, n_before in calibrated_pulses(args):
        dt_us = float(scan.meta["vh_scan"]["sampling_period"]) * 0.00625
        try:
            time, mean, sem = mean_waveform(traces, n_before, dt_us, calibration)
        except ValueError as reason:
            print(f"Skipping {canvas_name(row, 'pulse')}: {reason}")
            continue
        waveforms.append((row, time, mean, min(12, time[-1])))
        settings, pixel, _ = group
        source_key = (capacitance_setting(settings) if args.source_chip_dir is not None else settings, pixel)
        if source_key not in source_data:
            print(f"Missing Fe-55 calibration for {canvas_name(row, 'pulse')}")
            continue
        capacitance, cap_error = source_data[source_key]
        voltage_mv = args.thermal_factor * thermal_mv(row["temp_copper_c"])
        try:
            current, error, curve = fit_recovery(time, mean, sem, n_before, capacitance, voltage_mv)
        except ValueError as reason:
            print(f"Skipping {canvas_name(row, 'pulse')}: {reason}")
            continue
        waveforms[-1] = (row, time, mean, curve.GetXmax())
        title = (f'{row["chip"]} | pixel ({row["row"]},{row["col"]}), VBB {row["vbb_v"]:g} V, '
                 f'Vreset {row["vreset_mv"]:g} mV, Ireset {row["ireset_ua"]:g} #muA, '
                 f'copper {row["temp_copper_c"]:.2f} #circC')
        overlay(recovery, canvas_name(row, "pulse"), title, time, mean, sem,
                curve, "Time from trigger (#mus)", "Baseline-subtracted voltage (mV)",
                histogram_name="mean_fit", x_range=(-1, curve.GetXmax() + 2),
                curve_label=f"Fit ({current:.2f} pA, C={capacitance:.3f} fF)")
        groups[group].append(dict(row, ieff_pa=current, ieff_err_pa=error,
                                  capacitance_ff=capacitance, capacitance_err_ff=cap_error))

    qa_temperature = output.mkdir("qa_fixed_temperature")
    qa_current = output.mkdir("qa_fixed_ireset")
    pulse_qa(qa_temperature, waveforms, fixed_temperature=True)
    pulse_qa(qa_current, waveforms, fixed_temperature=False)
    results = []
    current_fits = {}
    for group, points in sorted(groups.items()):
        settings, pixel, vh = group
        try:
            fit = fit_currents(points, args.min_ieff, args.min_currents)
        except ValueError as reason:
            print(f"Skipping pulse leakage fit for pixel {pixel}, settings {settings}: {reason}")
            continue
        if fit is not None:
            current_fits[group] = fit
            results.append(dict(settings_fields(settings, pixel), vh_mv=vh, **fit))
    effective_current_canvases(output.mkdir("effective_current_vs_ireset"), groups, current_fits, args.min_ieff)
    temperature_canvases(output.mkdir("leakage_vs_temperature"), results,
                         "ileak_pa", "ileak_err_pa", "Ileak (pA)")
    print(f"Saved {recovery.GetListOfKeys().GetSize()} recovery canvases, "
          f"{qa_temperature.GetListOfKeys().GetSize()} fixed-temperature overlays, "
          f"{qa_current.GetListOfKeys().GetSize()} fixed-current overlays and {len(results)} leakage estimates")


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--source-chip-dir", type=Path,
                        help="Earlier chip directory providing a temperature-averaged Fe-55 calibration")
    parser.add_argument("--source-results", type=Path, help="Override the directory with Fe-55 analysis results")
    parser.add_argument("--min-currents", type=int, default=2, help="Minimum distinct reset-current settings")
    parser.add_argument("--min-ieff", type=float, default=30, help="Minimum effective current (pA)")
    parser.add_argument("--thermal-factor", type=float, default=1, help="Multiplier for kT/q")
    args = parser.parse_args()
    if args.min_currents < 2 or args.min_ieff < 0 or args.thermal_factor <= 0:
        parser.error("Require min-currents >= 2, min-ieff >= 0, and thermal-factor > 0")
    args.chip_dir = args.chip_dir.resolve()
    if args.source_chip_dir is not None:
        args.source_chip_dir = args.source_chip_dir.resolve()
    with root_file(args.output) as output:
        analyze(args, output)


if __name__ == "__main__":
    main()
