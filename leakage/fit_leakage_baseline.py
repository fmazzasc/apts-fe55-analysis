#!/usr/bin/env python3
"""Calibrate the ADC gain and estimate Ileak/m at a fixed Vreset."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import ROOT
import yaml

from leakage_common import (
    CENTRAL_PIXELS, CopperTemperatures, GainCalibration, calibrated_pulses, common_parser, raw_gain_statistics,
    results_path, scans, settings_fields, temperature_fields, thermal_mv,
)
from leakage_root import (
    baseline_distribution_canvas, baseline_event_canvas, baseline_halves_canvas, canvas_name, fit_baseline_distribution,
    fit_formula, fit_variable, overlay, point_overlay, root_file, temperature_canvases,
)


def fit_baselines(points):
    currents = np.array([point["ireset_ua"] for point in points])
    n_currents = len(np.unique(currents))
    if n_currents < 2 or np.any(currents <= 0):
        return None, None
    temperatures = temperature_fields(points)
    gain = np.mean([point["gain_adc_per_mv"] for point in points])
    amplitude = gain * thermal_mv(temperatures["temp_copper_c"])
    baselines = np.array([point["baseline_adc"] for point in points])
    weighted = all("baseline_sem_adc" in point for point in points)
    errors = np.array([point["baseline_sem_adc"] for point in points]) if weighted else None

    imin, imax = currents.min(), currents.max()
    lower, upper = -1000 * imax, imin * (1 - 1e-9)
    ymin = baselines[currents == imin].mean()
    ymax = baselines[currents == imax].mean()
    contrast = np.exp(np.clip((ymin - ymax) / amplitude, -700, 700))
    denominator = 1 / imin - contrast / imax
    initial_ratio = (1 - contrast) / denominator if denominator > 0 else 0
    initial_ratio = np.clip(initial_ratio, lower * 0.99, upper * 0.99)
    initial_offset = np.mean(baselines - amplitude * np.log1p(-initial_ratio / currents))

    model = fit_formula(currents, baselines, errors, "[0]+[2]*log(1-[1]/x)", [
        fit_variable("offset_adc", initial_offset),
        fit_variable("ileak_over_m_ua", initial_ratio, (lower, upper)),
        fit_variable("amplitude_adc", amplitude, fixed=True),
    ])
    result = dict(temperatures, ileak_over_m_ua=model.GetParameter(1), n_currents=n_currents)
    if weighted:
        dof = model.GetNDF()
        scale = np.sqrt(max(1, model.GetChisquare() / dof)) if dof else 1
        result["ileak_over_m_err_ua"] = model.GetParError(1) * scale
    return result, model


def gain_points(args, directory, *, chip_dir=None, accept_setting=None):
    chip_dir = chip_dir or args.chip_dir
    cache = args.gain_results or results_path(chip_dir, "gain")
    temperatures = CopperTemperatures(chip_dir)
    for scan in scans(chip_dir / "gain", "apts_gain_*.json"):
        chip, vbb, nominal, reference, *biases = scan.settings
        target = reference if args.vreset is None else args.vreset
        if accept_setting is not None and not accept_setting((chip, vbb, nominal, target, *biases)):
            continue
        path = cache / f"{scan.path.stem}_analysed.npz"
        if accept_setting is not None and not path.is_file():
            print(f"Skipping unavailable gain cache {path}")
            continue
        sem = None
        if path.is_file() and not args.raw_gain:
            with np.load(path) as data:
                voltages = data["vres_range"]
                baselines = data["baseline_all"].reshape(4, 4, -1)
                if "baseline_sem_adc" in data.files:
                    sem = data["baseline_sem_adc"].reshape(baselines.shape)
        else:
            voltages, baselines, sem, _ = raw_gain_statistics(scan)
        temperature = temperatures.read(scan, "gain")
        matching = np.flatnonzero(np.isclose(voltages, target, rtol=0, atol=1e-6))
        if len(matching) != 1:
            raise ValueError(f"Vreset {target:g} mV was not measured in {scan.path}")
        index = int(matching[0])
        for pixel in CENTRAL_PIXELS:
            try:
                gain = GainCalibration(voltages, baselines[pixel], reference)
            except ValueError as error:
                if accept_setting is None:
                    raise
                print(f"Skipping gain calibration for {scan.path.name}, pixel {pixel}: {error}")
                continue
            row = dict(settings_fields(scan.settings, pixel), ireset_ua=scan.current, run=scan.run)
            title = (f"{chip} | VBB {vbb:g} V, pixel ({pixel[0]},{pixel[1]}), "
                     f"Ireset {scan.current:g} #muA, copper {temperature:.2f} #circC")
            error = sem[pixel] if sem is not None else None
            overlay(directory, canvas_name(row, "adc"), title, voltages, baselines[pixel],
                    error, gain.forward, "Vreset (mV)", "ADC baseline (counts)",
                    histogram_name="adc_vs_vreset", curve_label="Calibration spline")
            slope = float(gain.adc_per_mv(target))
            if not np.isfinite(slope) or slope < args.min_relative_gain * gain.slope or slope <= 0:
                continue
            setting = (chip, vbb, nominal, float(voltages[index]), *biases)
            point = dict(temp_copper_c=temperature, ireset_ua=scan.current,
                         gain_adc_per_mv=slope, baseline_adc=baselines[pixel][index])
            if error is not None:
                point["baseline_sem_adc"] = max(error[index], 0.05)
            yield (setting, pixel), point


def pretrigger_canvases(args, directory):
    if not any((args.chip_dir / "vh_scan").rglob("vh_scan_*.json")):
        return
    groups = defaultdict(list)
    for key, row, _, _, traces, n_before in calibrated_pulses(args):
        baselines = traces[:, :n_before - 4].mean(axis=1)
        row.update(baseline_adc=baselines.mean(),
                   baseline_sem_adc=max(baselines.std(ddof=1) / np.sqrt(len(baselines)), 0.05))
        groups[key].append(row)

    for index, ((settings, pixel, vh), points) in enumerate(sorted(groups.items())):
        points.sort(key=lambda row: row["ireset_ua"])
        try:
            result, curve = fit_baselines(points)
        except ValueError as error:
            print(f"Skipping pretrigger fit for pixel {pixel}, settings {settings}: {error}")
            continue
        if result is None:
            continue
        chip, vbb, nominal, vreset, *_ = settings
        title = (f"{chip} | pixel ({pixel[0]},{pixel[1]}), VBB {vbb:g} V, Vreset {vreset:g} mV, "
                 f'copper {result["temp_copper_c"]:.2f} #circC')
        name = (f"pretrigger_vbb_{vbb:g}_temp_{nominal:g}_vreset_{vreset:g}_vh_{vh:g}"
                f"_pixel_{pixel[0]}{pixel[1]}_{index:03d}").replace(".", "p")
        point_overlay(directory, name, title,
                      [point["ireset_ua"] for point in points],
                      [point["baseline_adc"] for point in points],
                      [point["baseline_sem_adc"] for point in points],
                      curve, "Programmed Ireset (#muA)", "Pretrigger ADC baseline (counts)",
                      curve_label=f'Log fit (Ileak/m = {result["ileak_over_m_ua"]:.3g} #muA)')


def standalone_groups(run_dir, config, vreset, event_directory=None, distribution_directory=None,
                      halves_directory=None):
    groups = defaultdict(list)
    shape_probabilities = []
    mean_shifts = []
    half_comparisons = []
    biases = (*[float(config[key]) for key in ("ibiasn", "ibiasp", "ibias3", "ibias4")],
              int(config["mux_sel"]))
    files = sorted(run_dir.glob("baseline_*.csv"))
    if not files:
        raise ValueError(f"No baseline CSVs in {run_dir}")
    for index, path in enumerate(files, 1):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            meta = next(reader, None)
            if meta is None:
                print(f"Skipping empty CSV {path.name}")
                continue
            voltage = float(meta["vreset_mv"])
            if vreset is not None and voltage != vreset:
                continue
            fields = ("row", "column", "baseline_adc")
            if event_directory is not None or halves_directory is not None:
                fields += ("event",)
            columns = tuple(reader.fieldnames.index(key) for key in fields)
        samples = np.loadtxt(path, delimiter=",", skiprows=1, usecols=columns, ndmin=2)
        temperature = float(meta["temp_copper_c"])
        if not np.isfinite(temperature):
            raise ValueError(f"Missing measured copper temperature in {path}")
        setting = (str(config["chip_ID"]), float(meta["vbb_v"]), float(meta["temp_set"]), voltage, *biases)
        current = float(meta["ireset_ua"])
        event_series, distributions = {}, {}
        for pixel in CENTRAL_PIXELS:
            selected = (samples[:, 0] == pixel[0]) & (samples[:, 1] == pixel[1])
            adc = samples[selected, 2]
            if len(adc) < 2 or not np.isfinite(adc).all():
                raise ValueError(f"Invalid baseline samples in {path.name}, pixel {pixel}")
            sample_mean = float(adc.mean())
            if distribution_directory is None:
                mean = sample_mean
                error = float(adc.std(ddof=1) / np.sqrt(len(adc)))
            else:
                try:
                    hist, curve, probability = fit_baseline_distribution(adc, pixel)
                except ValueError as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
                distributions[pixel] = hist, curve, probability
                mean, error = curve.GetParameter(1), curve.GetParError(1)
                mean_shifts.append(abs(mean - sample_mean))
                if probability is not None:
                    shape_probabilities.append(probability)
            groups[(setting, pixel)].append(dict(
                ireset_ua=current, temp_copper_c=temperature, baseline_adc=mean,
                baseline_sem_adc=max(error, 0.05),
            ))
            if event_directory is not None or halves_directory is not None:
                event = samples[selected, 3]
                if not np.isfinite(event).all() or len(np.unique(event)) != len(event):
                    raise ValueError(f"Invalid event numbers in {path.name}, pixel {pixel}")
                event_series[pixel] = event, adc
        if event_series or distributions:
            chip, vbb, nominal, *_ = setting
            name = f"vbb_{vbb:g}_temp_{nominal:g}".replace(".", "p").replace("-", "m")
            title = (f"{chip} | VBB {vbb:g} V, Ireset {current:g} #muA, Vreset {voltage:g} mV, "
                     f"temperature setpoint {nominal:g} #circC")
            if event_directory is not None:
                target = event_directory.GetDirectory(name) or event_directory.mkdir(name)
                baseline_event_canvas(target, path.stem, title, event_series)
            if halves_directory is not None:
                target = halves_directory.GetDirectory(name) or halves_directory.mkdir(name)
                half_comparisons.extend(baseline_halves_canvas(target, path.stem, title, event_series))
            if distributions:
                target = distribution_directory.GetDirectory(name) or distribution_directory.mkdir(name)
                baseline_distribution_canvas(target, path.stem, title, distributions)
        if index % 200 == 0 or index == len(files):
            print(f"Read {index}/{len(files)} baseline CSVs", flush=True)
    if not groups:
        raise ValueError(f"No baseline measurements at the requested Vreset in {run_dir}")
    if mean_shifts:
        low_p = sum(p < 0.01 for p in shape_probabilities)
        print(f"Gaussian means used for {len(mean_shifts)} distributions. "
              f"Shape p < 0.01 for {low_p}/{len(shape_probabilities)} distributions with a test. "
              f"Absolute shift from the sample mean: median {np.median(mean_shifts):.3f} ADC, "
              f"maximum {max(mean_shifts):.3f} ADC.")
    if half_comparisons:
        delta, error, edge_delta = np.array(half_comparisons).T
        print(f"First/second half comparisons: {len(delta)}. Median signed difference {np.median(delta):+.3f} ADC, "
              f"median absolute difference {np.median(abs(delta)):.3f} ADC, "
              f"90th percentile absolute difference {np.percentile(abs(delta), 90):.3f} ADC, "
              f"median block SEM {np.median(error):.3f} ADC.")
        print(f"Second half lower in {np.count_nonzero(delta < 0)}/{len(delta)} comparisons. "
              f"Median signed difference between last and first 250 events {np.median(edge_delta):+.3f} ADC.")
    return groups


def data_only_canvas(directory, name, title, x, y, errors):
    graph = ROOT.TGraphErrors(len(x), x, y, np.zeros(len(x)), errors)
    graph.SetName("pretrigger_baseline")
    graph.SetTitle(f"{title};Programmed Ireset (#muA);Baseline ADC (counts)")
    graph.SetMarkerStyle(20)
    graph.SetMarkerSize(0.65)
    graph.SetMarkerColor(ROOT.kBlue + 1)
    graph.SetLineColor(ROOT.kBlue + 1)
    canvas = ROOT.TCanvas(name, title, 1050, 650)
    canvas.SetLeftMargin(0.13)
    canvas.SetGrid()
    graph.Draw("AP")
    canvas.Update()
    directory.WriteTObject(canvas, name)
    canvas.Close()


def calibration_setting(setting):
    return setting[:2] + setting[3:]


def gains_for_scan(x, nominal, by_temperature, transfer):
    """Keep the interpolation inside the calibrated IReset range."""
    temperatures = sorted(t for t, anchors in by_temperature.items() if len(anchors) >= 2)
    if not temperatures:
        return np.full(x.shape, np.nan), None
    if nominal in temperatures:
        lo = hi = nominal
    elif transfer:
        index = np.searchsorted(temperatures, nominal)
        lo = temperatures[max(0, index - 1)]
        hi = temperatures[min(index, len(temperatures) - 1)]
    else:
        return np.full(x.shape, np.nan), None

    def at_temperature(temp):
        anchors = by_temperature[temp]
        currents = sorted(anchors)
        return np.interp(x, currents, [np.mean(anchors[current]) for current in currents],
                         left=np.nan, right=np.nan)

    low = at_temperature(lo)
    if lo == hi:
        return low, (lo, hi)
    high = at_temperature(hi)
    weight = (nominal - lo) / (hi - lo)
    return (1 - weight) * low + weight * high, (lo, hi)


def standalone_canvases(args, output, groups, run_id):
    calibrations = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    gain_curves = output.mkdir("adc_vs_vreset")
    if args.gain_results:
        settings = {setting for setting, _ in groups}
        matching_conditions = {calibration_setting(setting) for setting in settings}

        def accept(setting):
            return (setting in settings or (args.transfer_gain_temperature
                    and calibration_setting(setting) in matching_conditions))

        for (setting, pixel), point in gain_points(args, gain_curves, chip_dir=args.gain_chip_dir,
                                                   accept_setting=accept):
            series = calibrations[calibration_setting(setting), pixel]
            series[setting[2]][point["ireset_ua"]].append(point["gain_adc_per_mv"])

    directory = output.mkdir("pretrigger_baseline_fits")
    results = []
    baseline_trends = []
    for (settings, pixel), points in sorted(groups.items()):
        points.sort(key=lambda row: row["ireset_ua"])
        chip, vbb, nominal, vreset, *_ = settings
        row = dict(settings_fields(settings, pixel), ireset_ua=points[0]["ireset_ua"], run=run_id)
        name = canvas_name(row, "baseline")
        temperature = temperature_fields(points)["temp_copper_c"]
        title = (f"{chip} | pixel ({pixel[0]},{pixel[1]}), VBB {vbb:g} V, Vreset {vreset:g} mV, "
                 f"copper {temperature:.2f} #circC")
        x, y, errors = (np.asarray([point[key] for point in points], dtype=np.float64)
                        for key in ("ireset_ua", "baseline_adc", "baseline_sem_adc"))

        baseline_trends.extend(dict(row, **point)
                               for point in points)
        curve = None
        gains, gain_temperatures = gains_for_scan(
            x, nominal, calibrations.get((calibration_setting(settings), pixel), {}),
            args.transfer_gain_temperature,
        )
        fit_points = [dict(point, gain_adc_per_mv=gain) for point, gain in zip(points, gains)
                      if np.isfinite(gain)]
        if fit_points:
            try:
                fit, curve = fit_baselines(fit_points)
            except ValueError as error:
                print(f"Skipping leakage fit for {name}: {error}")
            else:
                if fit is not None:
                    transferred = gain_temperatures != (nominal, nominal)
                    results.append(dict(row, **fit, transferred_gain=transferred))
        if curve is None:
            data_only_canvas(directory, name, f"{title} | no qualifying gain fit", x, y, errors)
        else:
            if transferred:
                lo, hi = gain_temperatures
                source = f"{lo:g}" if lo == hi else f"{lo:g} to {hi:g}"
                title += f" | gain from {source} #circC"
            point_overlay(directory, name, title, x, y, errors, curve,
                          "Programmed Ireset (#muA)", "Baseline ADC (counts)",
                          curve_label=f'Log fit (Ileak/m = {fit["ileak_over_m_ua"]:.3g} #muA)')

    trend_dir = output.mkdir("baseline_vs_temperature")
    temperature_canvases(trend_dir, baseline_trends, "baseline_adc", "baseline_sem_adc",
                         "Baseline ADC (counts)", nominal=True, by_ireset=True)
    temperature_canvases(output.mkdir("leakage_vs_temperature"), results,
                         "ileak_over_m_ua", "ileak_over_m_err_ua", "Ileak / m (#muA DAC)",
                         nominal=True)
    print(f"Saved {len(groups)} baseline canvases, {trend_dir.GetListOfKeys().GetSize()} baseline "
          f"temperature trends, {len(results)} leakage fits "
          f"({sum(row['transferred_gain'] for row in results)} using transferred gain), "
          f"and {gain_curves.GetListOfKeys().GetSize()} historical calibration canvases")



def main():
    parser = common_parser(__doc__)
    parser.add_argument("--vreset", type=float, help="One measured voltage to analyze (mV, default: operating Vreset)")
    parser.add_argument("--raw-gain", action="store_true", help="Decode the original gain events and estimate errors")
    parser.add_argument("--baseline-run", type=Path, help="Standalone baseline CSV run directory")
    parser.add_argument("--event-plots", action="store_true",
                        help="Save baseline versus event number with linear fits for each standalone scan point")
    parser.add_argument("--split-event-plots", action="store_true",
                        help="Compare first- and second-half baseline distributions for each standalone scan point")
    parser.add_argument("--gaussian-baseline", action="store_true",
                        help="Plot event baseline distributions and use fitted Gaussian means and errors")
    parser.add_argument("--gain-chip-dir", type=Path, help="Chip directory with historical gain metadata")
    parser.add_argument("--gain-carrier-version", type=float, help="Carrier mapping version used in the historical gain cache")
    parser.add_argument("--transfer-gain-temperature", action="store_true",
                        help="Allow standalone fits to interpolate gain in temperature at the same VBB, "
                             "using the nearest measured calibration outside its temperature range")
    parser.add_argument("--min-relative-gain", type=float, default=0.8,
                        help="Minimum local gain relative to the gain at the operating Vreset")
    args = parser.parse_args()
    if not 0 <= args.min_relative_gain <= 1:
        parser.error("--min-relative-gain must be between 0 and 1")
    args.chip_dir = args.chip_dir.resolve()
    run_dir = args.baseline_run
    if run_dir is None:
        configs = sorted((args.chip_dir / "baseline").glob("*/config.yml"))
        if len(configs) > 1:
            parser.error("Multiple standalone scans found. Select one with --baseline-run.")
        if configs:
            run_dir = configs[0].parent
    if run_dir is not None:
        with (run_dir / "config.yml").open() as stream:
            config = yaml.safe_load(stream)
        if args.raw_gain:
            parser.error("Standalone scans use cached gain calibration. Omit --raw-gain.")
        if args.gain_chip_dir and not args.gain_results:
            parser.error("For an external gain scan, specify its cache with --gain-results.")
        if args.gain_results:
            if args.gain_carrier_version is None:
                parser.error("Specify the cache's mapping version with --gain-carrier-version.")
            if args.gain_carrier_version != float(config["carrier_version"]):
                parser.error("The standalone scan and gain cache must use the same carrier mapping.")
        with root_file(args.output) as output:
            event_directory = output.mkdir("baseline_vs_event") if args.event_plots else None
            distribution_directory = output.mkdir("baseline_distributions") if args.gaussian_baseline else None
            halves_directory = output.mkdir("baseline_first_vs_second") if args.split_event_plots else None
            groups = standalone_groups(run_dir, config, args.vreset, event_directory,
                                       distribution_directory, halves_directory)
            standalone_canvases(args, output, groups, run_dir.name)
        return
    if args.event_plots or args.gaussian_baseline or args.split_event_plots:
        parser.error("Event and Gaussian plots require a standalone baseline CSV run")
    with root_file(args.output) as output:
        curves = output.mkdir("adc_vs_vreset")
        groups = defaultdict(list)
        for setting, point in gain_points(args, curves):
            groups[setting].append(point)
        results = []
        for (settings, pixel), points in sorted(groups.items()):
            try:
                fit, _ = fit_baselines(points)
            except ValueError as error:
                print(f"Skipping pixel {pixel}, settings {settings}: {error}")
                continue
            if fit is not None:
                results.append(dict(settings_fields(settings, pixel), **fit))
        temperature_canvases(output.mkdir("leakage_vs_temperature"), results,
                             "ileak_over_m_ua", "ileak_over_m_err_ua", "Ileak / m (#muA DAC)")
        pretrigger = output.mkdir("pretrigger_baseline_fits")
        pretrigger_canvases(args, pretrigger)
        print(f"Saved {curves.GetListOfKeys().GetSize()} calibration canvases, "
              f"{pretrigger.GetListOfKeys().GetSize()} pretrigger fits and {len(results)} baseline estimates")


if __name__ == "__main__":
    main()
