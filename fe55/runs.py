"""Source runs of a chip directory, as written by run_scans.py:
    <chip_dir>/source/apts_source_<ts>_VBB<v>_IRESET<i>_Temp<t>.raw (+ .json)
    <chip_dir>/gain/apts_gain_<ts>_VBB<v>_IRESET<i>_Temp<t>.raw     (+ .json)
"""
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

TAG_RE = re.compile(r'_VBB(?P<vbb>[\d.]+)_IRESET(?P<ireset>[\d.]+)_Temp(?P<temp>-?[\d.]+)$')


@dataclass(frozen=True)
class Run:
    raw: Path
    gain_raw: Path
    vbb: float
    ireset: float       # uA
    temp_set: float     # deg C
    temp_meas: float    # copper plate, deg C
    chip: str

    @property
    def stem(self):
        return self.raw.stem

    @property
    def key(self):
        return (self.vbb, self.ireset, self.temp_set)


def copper_temperature_from_csv(chip_dir, stem, chip, vbb, ireset, temp):
    """temp_copper of the matching source_scan row of <chip_dir>/scan_timestamp_<ts>_<chip>.csv (older scans),
    the setpoint if missing."""
    ts = re.match(r'apts_source_(\d{8}_\d{6})', stem)
    f = chip_dir / f'scan_timestamp_{ts[1]}_{chip}.csv' if ts else None
    if f and f.is_file():
        with open(f) as fh:
            for row in csv.DictReader(fh):
                try:
                    if (row['scan_name'] == 'source_scan' and abs(float(row['vbb']) - vbb) < 1e-6
                            and abs(float(row['ireset']) - ireset) < 1e-6 and abs(float(row['temp_set']) - temp) < 1e-6):
                        return float(row['temp_copper'])
                except (KeyError, ValueError):
                    continue
    print(f'WARNING: no measured copper temperature for {stem}: the setpoint is used')
    return temp


def find_runs(chip_dir, vbb_sel=None, exclude=()):
    """Source runs with their gain run, sorted by (VBB, I_reset, T). For repeated settings the latest run is kept."""
    runs = {}
    for raw in sorted((chip_dir / 'source').glob('apts_source_*.raw')):
        if raw.stem in exclude:
            print(f'Excluded by the config: {raw.name}')
            continue
        m = TAG_RE.search(raw.stem)
        if not m:
            print(f'Skipping {raw.name}: no VBB/IRESET/Temp tag')
            continue
        vbb, ireset, temp = (float(m[k]) for k in ('vbb', 'ireset', 'temp'))
        if vbb_sel and not any(abs(vbb - v) < 1e-6 for v in vbb_sel):
            continue
        meta = json.loads(raw.with_suffix('.json').read_text())
        gains = sorted((chip_dir / 'gain').glob(f'apts_gain_*{m[0]}.raw'))
        if not gains:
            print(f'Skipping {raw.name}: no gain run with tag {m[0]}')
            continue
        t_meas = meta.get('temperature_copper_plate')
        if t_meas is None:
            t_meas = copper_temperature_from_csv(chip_dir, raw.stem, meta['chip_ID'], vbb, ireset, temp)
        run = Run(raw, gains[-1], vbb, ireset, temp, float(t_meas), meta['chip_ID'])
        if run.key in runs:  # file names start with the timestamp: the later run wins
            print(f'Repeated settings {run.key}: using {raw.name}, dropping {runs[run.key].raw.name}')
        runs[run.key] = run
    return sorted(runs.values(), key=lambda r: r.key)
