"""Read run_scans.py records and APTS gain and pulse data."""

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ROOT

BOLTZMANN = 1.380649e-23
ELEMENTARY_CHARGE = 1.602176634e-19
CENTRAL_PIXELS = ((1, 1), (1, 2), (2, 1), (2, 2))
RUN_ID = re.compile(r"\d{8}_\d{6}")

def thermal_mv(temp_c):
    return 1000 * BOLTZMANN * (temp_c + 273.15) / ELEMENTARY_CHARGE


def read_json(path):
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Scan:
    path: Path
    meta: dict

    @property
    def run(self):
        match = RUN_ID.search(self.path.name)
        if match is None:
            raise ValueError(f"No acquisition ID in {self.path}")
        return match.group()

    @property
    def settings(self):
        return (
            str(self.meta["chip_ID"]),
            float(self.meta["vbb"]),
            float(self.meta["temp"]),
            float(self.meta["vreset"]),
            *(float(self.meta[name]) for name in ("ibiasn", "ibiasp", "ibias3", "ibias4")),
            int(self.meta["mux_sel"]),
        )

    @property
    def current(self):
        return float(self.meta["ireset"])


def scans(directory, pattern):
    records = [Scan(path, read_json(path)) for path in sorted(directory.rglob(pattern))]
    if not records:
        raise ValueError(f"No {pattern} files in {directory}")
    return records


class CopperTemperatures:
    def __init__(self, chip_dir):
        self.rows = defaultdict(list)
        for path in sorted(chip_dir.glob("scan_timestamp_*.csv")):
            run = RUN_ID.search(path.name).group()
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    try:
                        key = (run, row["scan_name"], *(float(row[k]) for k in ("vbb", "ireset", "temp_set")))
                        temp = float(row["temp_copper"])
                        voltage = float(row["vreset"]) if row.get("vreset") else None
                    except ValueError:
                        continue
                    if np.isfinite(temp):
                        self.rows[key].append((voltage, temp))

    def read(self, scan, name):
        direct = scan.meta.get("temp_copper")
        if direct not in (None, "", "N/A") and np.isfinite(float(direct)):
            return float(direct)
        _, vbb, nominal, vreset, *_ = scan.settings
        key = (scan.run, name, vbb, scan.current, nominal)
        matches = [temp for voltage, temp in self.rows[key] if voltage in (None, vreset)]
        if len(matches) != 1:
            raise ValueError(f"Expected one copper temperature for {scan.path}, found {len(matches)}")
        return matches[0]


def frames_for(scan, total, selected):
    """Decode selected acquisitions, preserving block positions after malformed events."""
    from mlr1daqboard import APTSDecoder, Carrier

    raw = scan.path.with_suffix(".raw")
    decoder = APTSDecoder(raw, progress_bar=False)
    mapping = Carrier(scan.meta["chip_ID"]).mapping
    n_frames = int(scan.meta["n_frames_before"]) + int(scan.meta["n_frames_after"])
    damaged = 0
    for index in range(total):
        if decoder.is_done():
            raise ValueError(f"{raw} ended at event {index} of {total}")
        previous_offset = decoder.i
        try:
            frames, _ = decoder.get_next_event(mapping)
        except AssertionError as error:
            if previous_offset == decoder.i:
                raise ValueError(f"{raw}: {error}") from error
            damaged += 1
            continue
        if frames.shape != (4, 4, n_frames):
            damaged += 1
            continue
        if index in selected:
            yield index, frames
    if not decoder.is_done():
        raise ValueError(f"{raw} contains more than {total} events")
    if damaged:
        print(f"{raw.name}: skipped {damaged} malformed events")


def gain_arrays(scan, cache):
    path = cache / f"{scan.path.stem}_analysed.npz"
    if path.is_file():
        with np.load(path) as data:
            return data["vres_range"], data["baseline_all"].reshape(4, 4, -1)

    voltage, mean, _, _ = raw_gain_statistics(scan)
    return voltage, mean


def raw_gain_statistics(scan):
    """Summarize event means in the original gain acquisition blocks."""
    meta = scan.meta
    gain = meta.get("gain", meta)
    max_vreset = gain.get("max_vres", 900)
    if isinstance(max_vreset, dict):
        max_vreset = max_vreset[str(meta["proximity_version"])]
    voltages = np.arange(20, max_vreset + 1, 10)
    triggers = int(gain["ntrg_vres"])
    total = triggers * len(voltages)
    sums = np.zeros((4, 4, len(voltages)))
    squares = np.zeros_like(sums)
    counts = np.zeros(len(voltages), dtype=int)
    for index, frames in frames_for(scan, total, range(total)):
        step = index // triggers
        event_mean = frames.mean(axis=2)
        sums[:, :, step] += event_mean
        squares[:, :, step] += event_mean ** 2
        counts[step] += 1
    if np.any(counts < 2):
        raise ValueError(f"Fewer than two valid events at a gain scan step in {scan.path}")
    mean = sums / counts
    variance = np.maximum(0, squares / counts - mean ** 2)
    return voltages, mean, np.sqrt(variance / (counts - 1)), counts


class GainCalibration:
    def __init__(self, voltages, adc, operating_mv):
        # Keep the increasing branch containing the operating point.
        nearest = np.searchsorted(voltages, operating_mv)
        if nearest == 0 or nearest == len(voltages):
            raise ValueError("Operating Vreset is outside the gain scan interior")
        stops = np.flatnonzero(np.diff(adc) <= 0)
        left = stops[stops < nearest]
        right = stops[stops >= nearest]
        start = int(left[-1] + 1) if len(left) else 0
        stop = int(right[0] + 1) if len(right) else len(adc)
        if stop - start < 3 or not voltages[start] <= operating_mv <= voltages[stop - 1]:
            raise ValueError("Gain scan is not monotonic around operating Vreset")
        x, y = voltages[start:stop], adc[start:stop]
        x, y = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, y))
        self.voltages = x
        self.adc = y
        self.forward = ROOT.TSpline3("adc_vs_vreset", x, y, len(x))
        self.inverse = ROOT.TSpline3("vreset_vs_adc", y, x, len(x))
        self.slope = self.forward.Derivative(float(operating_mv))
        if not np.isfinite(self.slope) or self.slope <= 0:
            raise ValueError("Invalid gain at operating Vreset")


    def adc_per_mv(self, values):
        return self._evaluate(values, self.voltages, self.forward.Derivative)

    def to_mv(self, values):
        return self._evaluate(values, self.adc, self.inverse.Eval)

    @staticmethod
    def _evaluate(values, knots, evaluate):
        values = np.asarray(values)
        flat = values.ravel()
        inside = (flat >= knots[0]) & (flat <= knots[-1])
        result = np.full(flat.shape, np.nan)
        result[inside] = np.fromiter((evaluate(float(v)) for v in flat[inside]),
                                     dtype=np.float64, count=np.count_nonzero(inside))
        return result.reshape(values.shape)


class GainScans:
    def __init__(self, chip_dir, cache):
        self.cache = cache
        self.records = {}
        self.arrays = {}
        for scan in scans(chip_dir / "gain", "apts_gain_*.json"):
            key = (scan.run, scan.settings, scan.current)
            if key in self.records:
                raise ValueError(f"Duplicate gain setting for {scan.path}")
            self.records[key] = scan

    def for_pixel(self, pulse, pixel):
        key = (pulse.run, pulse.settings, pulse.current)
        # A gain acquisition sweeps Vreset and can also calibrate other pulse
        # operating voltages measured with the same remaining settings.
        if key not in self.records:
            chip, vbb, nominal, _, *biases = pulse.settings
            matches = [
                candidate for candidate in self.records
                if candidate[0] == pulse.run and candidate[2] == pulse.current
                and candidate[1][:3] == (chip, vbb, nominal) and candidate[1][4:] == tuple(biases)
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one matching gain scan for {pulse.path}, found {len(matches)}")
            key = matches[0]
        if key not in self.arrays:
            self.arrays[key] = gain_arrays(self.records[key], self.cache)
        voltage, adc = self.arrays[key]
        return GainCalibration(voltage, adc[pixel], pulse.settings[3]), self.records[key].path


def pulse_events(scan, requested_vh):
    meta = scan.meta
    config = meta["vh_scan"]
    if config["pulse"] != "f":
        raise ValueError(f"{scan.path}: full-matrix pulsing (pulse=f) is required")
    lo, hi, step = (config[k] for k in ("vh_min", "vh_max", "vh_step"))
    voltages = np.arange(lo, hi + step / 2, step)
    voltages = voltages[voltages <= hi]
    if not np.isclose(voltages[-1], hi):
        voltages = np.append(voltages, hi)
    vh = hi if requested_vh is None else requested_vh
    match = np.flatnonzero(np.isclose(voltages, vh))
    if len(match) != 1:
        raise ValueError(f"V_H={vh:g} mV is absent in {scan.path}")
    triggers = int(config["ntrg"])
    start = int(match[0]) * triggers
    events = [frames for _, frames in frames_for(scan, len(voltages) * triggers, range(start, start + triggers))]
    if len(events) < 2:
        raise ValueError(f"Too few valid pulses in {scan.path} at V_H={vh:g} mV")
    return vh, np.stack(events)


def settings_fields(settings, pixel):
    chip, vbb, nominal, vreset, ibiasn, ibiasp, ibias3, ibias4, mux = settings
    return dict(chip=chip, vbb_v=vbb, temp_set_c=nominal, vreset_mv=vreset,
                row=pixel[0], col=pixel[1], ibiasn_ua=ibiasn, ibiasp_ua=ibiasp,
                ibias3_ua=ibias3, ibias4_ua=ibias4, mux_sel=mux)


def temperature_fields(points):
    temperatures = [point["temp_copper_c"] for point in points]
    if not temperatures:
        return {}
    return dict(temp_copper_c=np.mean(temperatures),
                temp_copper_min_c=min(temperatures), temp_copper_max_c=max(temperatures))


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("chip_dir", type=Path, help="Chip directory created by run_scans.py")
    parser.add_argument("--output", type=Path, required=True, help="Destination ROOT file for this scan")
    parser.add_argument("--gain-results", type=Path, help="Directory with existing gain *_analysed.npz files")
    parser.add_argument("--vh", type=float, help="Injection voltage in mV (default: highest recorded)")
    return parser


def results_path(chip_dir, kind):
    versioned = chip_dir / "analysis_v3.1" / "results" / kind
    return versioned if versioned.is_dir() else chip_dir / "results" / kind


def calibrated_pulses(args):
    gain = GainScans(args.chip_dir, args.gain_results or results_path(args.chip_dir, "gain"))
    temperatures = CopperTemperatures(args.chip_dir)
    for scan in scans(args.chip_dir / "vh_scan", "vh_scan_*.json"):
        temperature = temperatures.read(scan, "vh")
        vh, events = pulse_events(scan, args.vh)
        n_before = int(scan.meta["n_frames_before"])
        if n_before < 8:
            raise ValueError(f"Too few pretrigger frames in {scan.path}")
        for pixel in CENTRAL_PIXELS:
            calibration, gain_path = gain.for_pixel(scan, pixel)
            fields = dict(settings_fields(scan.settings, pixel), vh_mv=vh,
                          temp_copper_c=temperature, ireset_ua=scan.current,
                          gain_adc_per_mv=calibration.slope, n_pulses=len(events),
                          run=scan.run, pulse_scan=str(scan.path), gain_scan=str(gain_path))
            traces = events[:, pixel[0], pixel[1], :]
            yield (scan.settings, pixel, vh), fields, scan, calibration, traces, n_before
