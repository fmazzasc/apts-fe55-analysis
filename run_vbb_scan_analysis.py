#!/usr/bin/env python3
"""
Run the full APTS source analysis for every back-bias (VBB) taken for one chip.

Expects the layout written by run_scans.py:
    <chip_dir>/source/apts_source_<ts>_VBB<v>_IRESET<i>_Temp<t>.raw (+ .json)
    <chip_dir>/gain/apts_gain_<ts>_VBB<v>_IRESET<i>_Temp<t>.raw   (+ .json)

For each source run it:
  1. analyses the gain run with the same VBB/IRESET/Temp tag (analysis_gain.py)
  2. decodes the source run (apts_decode.py)
  3. runs the full chain (run_full_analysis.py) in its own directory
and finally plots the main results vs VBB.

Output (default: inside <chip_dir>):
    results/gain/                       gain calibration files (*_analysed.npz)
    results/source/<run>.npy            decoded source data
    results/source/<run>/               per-VBB analysis (Analysis/, Data_Quality/, ...)
    results/source/summary_vs_vbb.pdf   main results vs VBB

Any option not listed below is forwarded to run_full_analysis.py, e.g.
    ./run_vbb_scan_analysis.py /data/AF10P5_W22S7B09 -thrv 15 -ls
The APTS analysis scripts are taken from --apts_dir (or $APTS_ANALYSIS_DIR), e.g.
    ./run_vbb_scan_analysis.py /data/AF10P5_W22S7B09 --apts_dir ~/apts-dpts-ce65-daq-software/analysis/apts
"""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG_RE = re.compile(r'(_VBB[\d.]+_IRESET[\d.]+_Temp[^/]+)$')


APTS_SCRIPTS = ('analysis_gain.py', 'apts_decode.py', 'run_full_analysis.py')


def run(script, *args, apts_dir):
    # main() has already os.chdir'ed into apts_dir: the analysis scripts import sibling modules and
    # open helper files (e.g. library_seed_1640.json) by relative path
    cmd = [sys.executable, script] + list(args)
    print('>>', ' '.join(str(c) for c in cmd), flush=True)
    # also expose the repo root, which holds the (possibly not pip-installed) mlr1daqboard package
    roots = [str(apts_dir)] + [str(p) for p in apts_dir.parents if (p / 'mlr1daqboard').is_dir()][:1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, roots + [os.environ.get('PYTHONPATH')])))
    subprocess.run([str(c) for c in cmd], cwd=apts_dir, env=env, check=True)


def analyse_one(source_raw, gain_dir, out_dir, args, extra):
    stem = source_raw.stem
    tag = TAG_RE.search(stem).group(1)

    # 1. gain calibration
    gain_raws = sorted(gain_dir.glob(f'apts_gain_*{tag}.raw'))
    if not gain_raws:
        raise FileNotFoundError(f'No gain run matching {tag} in {gain_dir}')
    gain_raw = gain_raws[-1]
    calib = out_dir / 'results' / 'gain' / (gain_raw.stem + '_analysed.npz')
    if args.redo_decoding or not calib.is_file():
        run('analysis_gain.py', gain_dir, '-infile', gain_raw.name, '-odir', out_dir,
            *(['--safe_calib'] if args.safe_calib else []), apts_dir=args.apts_dir)
        if not calib.is_file():  # analysis_gain.py logs exceptions instead of failing
            raise RuntimeError(f'Gain analysis failed for {gain_raw}')

    # 2. decoding
    decoded = out_dir / 'results' / 'source' / (stem + '.npy')
    if args.redo_decoding or not decoded.is_file():
        run('apts_decode.py', source_raw, '--dir_out', out_dir, apts_dir=args.apts_dir)

    # 3. full analysis, one directory per run
    run_dir = out_dir / 'results' / 'source' / stem
    run('run_full_analysis.py', decoded, run_dir, '--file_calibration', calib,
        *(['--safe_calib'] if args.safe_calib else []), *extra, apts_dir=args.apts_dir)


def plot_summary(result_files, out_file):
    results = []
    for f in result_files:
        if f.is_file():
            with open(f) as jf:
                results.append(json.load(jf))
    results.sort(key=lambda r: r['vbb'])
    for r in results:
        if r.get('C') is not None:
            r['C'] = r['C'] * 1e15  # analysis.py stores the capacitance in F
    quantities = [  # (key, label); only those present in the results are plotted
        ('seed_1640', 'Fe55 seed peak (1640 e$^-$) [mV]'),
        ('noise', 'Noise [mV]'),
        ('CCE', 'CCE [%]'),
        ('C', 'Capacitance [fF]'),
        ('Mean_cluster_size', 'Mean cluster size'),
    ]
    quantities = [q for q in quantities if any(r.get(q[0]) is not None for r in results)]
    if not results or not quantities:
        print('No results to summarise.')
        return

    fig, axs = plt.subplots(1, len(quantities), figsize=(4.5 * len(quantities), 4), squeeze=False)
    print(f"\n{'VBB [V]':>8}" + ''.join(f'{k:>20}' for k, _ in quantities))
    for r in results:
        print(f"{r['vbb']:>8}" + ''.join(f'{r[k]:>20.3f}' if r.get(k) is not None else f"{'-':>20}" for k, _ in quantities))
    for ax, (key, label) in zip(axs[0], quantities):
        rs = [r for r in results if r.get(key) is not None]  # e.g. runs analysed with --no_fit have no peak values
        yerr = [r.get(key + '_err', 0) for r in rs] if key == 'seed_1640' else None
        ax.errorbar([r['vbb'] for r in rs], [r[key] for r in rs], yerr=yerr, marker='o', capsize=3)
        ax.set_xlabel('$V_{BB}$ [V]')
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{results[0]['chip_ID']}  -  $I_{{reset}}$ = {results[0].get('ireset')}, T = {results[0].get('temp')}")
    fig.tight_layout()
    fig.savefig(out_file)
    fig.savefig(out_file.with_suffix('.png'), dpi=100)
    print(f'\nSummary plot: {out_file}')


def main():
    parser = argparse.ArgumentParser(
        description='Run the APTS source analysis for all back-bias values of a chip. '
                    'Unknown options are forwarded to run_full_analysis.py.')
    parser.add_argument('chip_dir', type=Path, help='Chip data directory containing source/ and gain/ '
                        '(e.g. /data3/fmazzasc/almira/apts/AF10P5_W22S7B09)')
    parser.add_argument('--apts_dir', type=Path,
                        default=os.environ.get('APTS_ANALYSIS_DIR',
                                               '/home/fmazzasc/apts-dpts-ce65-daq-software/analysis/apts'),
                        help='APTS analysis directory containing analysis_gain.py, apts_decode.py, '
                             'run_full_analysis.py (default: $APTS_ANALYSIS_DIR, else %(default)s)')
    parser.add_argument('--output_directory', '-odir', type=Path, default=None,
                        help='Where to write results/ (default: chip_dir)')
    parser.add_argument('--vbb', type=float, nargs='+', default=None,
                        help='Only analyse these VBB values (default: all found)')
    parser.add_argument('--safe_calib', action='store_true',
                        help='Monotonic linear gain calibration (robust for irradiated chips)')
    parser.add_argument('--redo_decoding', action='store_true',
                        help='Redo gain analysis and decoding even if their outputs exist')
    parser.add_argument('--jobs', '-j', type=int, default=1,
                        help='Number of VBB runs analysed in parallel (each needs ~15 GB RAM)')
    args, extra = parser.parse_known_args()

    args.apts_dir = args.apts_dir.expanduser().resolve()
    missing = [s for s in APTS_SCRIPTS if not (args.apts_dir / s).is_file()]
    if missing:
        sys.exit(f'{args.apts_dir} is not the APTS analysis dir (missing {missing}); pass --apts_dir')

    chip_dir = args.chip_dir.resolve()
    out_dir = (args.output_directory or chip_dir).resolve()
    # resolve every user path *before* entering the analysis dir, then work from there
    os.chdir(args.apts_dir)
    sys.path.insert(0, str(args.apts_dir))
    print(f'Working in APTS analysis dir: {args.apts_dir}')
    source_dir, gain_dir = chip_dir / 'source', chip_dir / 'gain'

    source_raws = [f for f in sorted(source_dir.glob('apts_source_*.raw')) if TAG_RE.search(f.stem)]
    if args.vbb is not None:
        source_raws = [f for f in source_raws
                       if any(abs(float(re.search(r'_VBB([\d.]+)', f.stem).group(1)) - v) < 1e-6 for v in args.vbb)]
    if not source_raws:
        sys.exit(f'No source runs found in {source_dir}')
    print('Source runs:\n  ' + '\n  '.join(f.name for f in source_raws))

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {f: pool.submit(analyse_one, f, gain_dir, out_dir, args, extra) for f in source_raws}
    failed = []
    for f, fut in futures.items():
        try:
            fut.result()
        except Exception as e:
            print(f'FAILED {f.name}: {e}')
            failed.append(f.name)

    # summary of all runs analysed so far in this output directory (also from previous invocations)
    source_out = out_dir / 'results' / 'source'
    plot_summary(sorted(source_out.glob('*/Analysis/results_*.json')), source_out / 'summary_vs_vbb.pdf')
    if failed:
        sys.exit(f'{len(failed)} run(s) failed: {failed}')


if __name__ == '__main__':
    main()
