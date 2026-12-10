#!/usr/bin/env python3
"""
Fe55 Kalpha peak of an APTS chip vs I_reset and temperature, for each VBB, pixel selection and amplitude estimator.

    python fe55_scan.py fe55_configs/<chip>.yaml -j 24 [--recovery] [--fit_only] [--selections seed pixel_22]

1. Processing (fe55/processing.py, skipped with --fit_only): gain calibration, decoding, signal extraction and
   clusterisation of every source run with the DAQ analysis modules; per-event arrays cached in <cache>.
2. Spectrum fits (fe55/lineshape.py) of every run and selection (seed, seed_cs1, pixel_<rc>), with the maximum
   estimator: the sample at the frame of the matrix-wide maximum.
3. With recovery (recovery.enabled or --recovery), fe55/discharge.py: per run and central pixel, prefit of the mean
   pulse of the Kalpha events with
       V(t) = V_T ln[1 + (exp(V_peak / V_T) - 1) exp(-k (t - t_ref) / V_T)]
   then a one-parameter fit of V_peak of every event (k, V_T from the prefit of the pixel) and the same spectrum
   fits on the V_peak spectra (recovery estimator).

Output: results/fe55_scan/<chip>/fe55_<chip>.root (config output_file)
    info/                              config text, chip, fluence, run list
    tables/                            TTrees: peaks_<selection>_<estimator>, prefits, ileak
    <selection>/<estimator>/VBB<v>/    fe55_fits/{all,shapes,vs_temperature,vs_ireset}, h2 maps, slices_vs_*
    <selection>/<estimator>/summary/   all VBB overlaid per slice, slopes vs VBB
    <selection>/baseline/              per-event baseline fits, noise, maps, slices
    discharge/VBB<v>/pixel_<rc>/       recovery_fits, mean_pulses_vs_ireset, mean_pulses_vs_temperature
    discharge/VBB<v>/                  k, V_T, I_eff vs I_reset (I_eff = m I_reset - I_leak), I_eff vs T, I_leak vs T
    comparison/pixels/<estimator>/VBB<v>/      peak vs I_reset of the four pixels and the seed, slope vs T
    comparison/estimators/VBB<v>/<selection>/  maximum vs recovery vs mean-pulse V_peak, slope vs T
    summary/                           I_reset and T slopes vs VBB, maximum and recovery
"""
import argparse
import shutil
import sys
from functools import partial

from fe55 import output, pipeline
from fe55.common import CENTRAL_PIXELS, ESTIMATORS
from fe55.config import check_apts_dir, expand_selections, load_config, output_file
from fe55.processing import is_cached, process_gain, process_source, processing_settings, run_pool
from fe55.runs import find_runs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', help='YAML config of the chip (fe55_configs/)')
    p.add_argument('--jobs', '-j', type=int, default=4, help='parallel processes (default %(default)s)')
    p.add_argument('--redo', action='store_true', help='redo the gain analysis and the processing even if cached')
    p.add_argument('--fit_only', action='store_true', help='only fit the cached data')
    p.add_argument('--keep_intermediate', action='store_true', help='keep the decoded/calibrated arrays in <cache>/work')
    p.add_argument('--recovery', action='store_true', help='also run the recovery estimator (= recovery.enabled)')
    p.add_argument('--selections', nargs='+', help='override the selections of the config (seed seed_cs1 pixels pixel_<rc>)')
    return p.parse_args()


def process(runs, opts):
    gains = sorted({r.gain_raw for r in runs})
    gres = run_pool(partial(process_gain, cache=opts.cache, apts_dir=opts.apts_dir, safe_calib=opts.safe_calib,
                            redo=opts.redo), gains, opts.jobs, 'gain', name=lambda g: g.name)
    todo = [r for r in runs if not isinstance(gres[r.gain_raw], Exception)]
    run_pool(partial(process_source, cache=opts.cache, apts_dir=opts.apts_dir, opts=opts), todo, opts.jobs, 'source',
             name=lambda r: r.stem)
    if not opts.keep_intermediate:
        shutil.rmtree(opts.cache / 'work', ignore_errors=True)


def good(res):
    return {run: r for run, r in res.items() if not isinstance(r, Exception)}


def print_peaks(title, results):
    print(f"\n{title}\n{'VBB':>5} {'Ireset':>7} {'Tset':>5} {'Tmeas':>7} {'peak [mV]':>16} {'sigma [mV]':>11} {'chi2/ndf':>9}")
    for run, spec in sorted(results.items(), key=lambda kv: kv[0].key):
        fit = spec['fit']
        head = f'{run.vbb:>5g} {run.ireset:>7g} {run.temp_set:>5g} {run.temp_meas:>7.2f}'
        print(head + (f" {fit['mean']:>8.2f} +- {fit['mean_err']:<5.2f} {fit['sigma']:>11.2f} {fit['chi2_ndf']:>9.2f}"
                      + ('' if fit['ok'] else '  FAILED') if fit else '  no peak found')
              + (f"  ({spec['n_excluded']} events without recovery value)" if spec.get('n_excluded') else ''))


def main():
    args = parse_args()
    cfg, opts = load_config(args.config)
    opts.jobs, opts.redo, opts.keep_intermediate = args.jobs, args.redo, args.keep_intermediate
    if args.recovery:
        opts.recovery.enabled = True
    if args.selections:
        opts.selections = expand_selections(args.selections)
    print(f'Config: {opts.config_path}\nSelections: {", ".join(opts.selections)}; estimators: maximum'
          + (', recovery' if opts.recovery.enabled else ''))

    runs = find_runs(opts.chip_dir, opts.vbb, set(opts.exclude))
    if not runs:
        sys.exit(f'No source runs in {opts.chip_dir / "source"}')
    chip = runs[0].chip
    print(f'{len(runs)} source runs for {chip}' + (f', fluence {opts.fluence:.3g} 1 MeV n_eq/cm^2' if opts.fluence is not None else ''))
    if not args.fit_only:
        check_apts_dir(opts.apts_dir)
        process(runs, opts)
    settings = processing_settings(opts)
    missing = [r for r in runs if not is_cached(opts.cache, r, settings)]
    for r in missing:
        print(f'{r.stem}: not processed with the current settings, skipped (run without --fit_only)')
    runs = [r for r in runs if r not in missing]
    runs_by_key = {r.key: r for r in runs}

    # maximum estimator (ROOT only in the workers until the output is written)
    maxres = good(run_pool(partial(pipeline.fit_maximum, cache=opts.cache, opts=opts), runs, opts.jobs, 'fit maximum',
                           name=lambda r: r.stem))
    results = {(sel, 'maximum'): {run: maxres[run][sel]['spectrum'] for run in maxres} for sel in opts.selections}

    recres = {}
    if opts.recovery.enabled:
        peaks = {run.key: {sel: (s['fit']['mean'], s['fit']['sigma']) if s['fit'] and s['fit']['ok'] else None
                           for sel, s in ((sel, maxres[run][sel]['spectrum']) for sel in opts.selections)}
                 for run in maxres}
        recres = good(run_pool(partial(pipeline.fit_recovery, cache=opts.cache, opts=opts, peaks=peaks), list(maxres),
                               opts.jobs, 'fit recovery', name=lambda r: r.stem))
        for sel in opts.selections:
            results[(sel, 'recovery')] = {}
            for run, rr in recres.items():
                spec = rr['spectra'][sel]
                spec['n_excluded'] = rr['excluded'][sel]
                results[(sel, 'recovery')][run] = spec
        print('\nFailed prefits (the events of that pixel get no recovery value) and per-event fits without convergence:')
        for run, rr in sorted(recres.items(), key=lambda kv: kv[0].key):
            for k, px in rr['pixels'].items():
                if px['error'] or px['n_unconverged']:
                    print(f'  VBB {run.vbb:g}, Ireset {run.ireset:g}, T {run.temp_set:g}, pixel {CENTRAL_PIXELS[k]}: '
                          + (px['error'] or f"{px['n_unconverged']} events without convergence"))

    for (sel, est), res in results.items():
        print_peaks(f'{sel}, {est}', res)

    # output
    from fe55.plots import setup_root
    ROOT = setup_root()
    out_path = output_file(opts, chip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = ROOT.TFile(str(out_path), 'RECREATE')
    w = output.Writer(ROOT, fout, chip, opts.fluence)
    output.write_info(w, opts, runs)
    by_key = lambda res: {run.key: v for run, v in res.items()}
    table, slices_by = {}, {}
    for sel in opts.selections:
        output.write_baseline(w, sel, by_key(maxres), runs_by_key, opts)
        for est in ESTIMATORS:
            if (sel, est) in results:
                print(f'\n{sel}/{est}: linear fits')
                res = by_key(results[(sel, est)])
                slices_by[(sel, est)] = output.write_estimator(w, sel, est, res, runs_by_key, opts)
                table[(sel, est)] = output.peak_rows(res, runs_by_key)
                output.write_tree(w, 'tables', f'peaks_{sel}_{est}', table[(sel, est)], output.PEAK_FIELDS)
    prefits = {}
    if recres:
        for run, rr in recres.items():
            for k, px in rr['pixels'].items():
                prefits[(*run.key, k)] = px
        output.add_capacitance(prefits, {s: table[(s, 'recovery')] for s, e in table if e == 'recovery'})
        leak_rows = output.write_discharge(w, prefits, runs_by_key)
        output.write_tree(w, 'tables', 'prefits', output.prefit_rows(prefits, runs_by_key), output.PREFIT_FIELDS)
        output.write_tree(w, 'tables', 'ileak', leak_rows,
                          ('vbb', 'temp_set', 'temp_meas', 'row', 'col', 'm', 'm_err', 'ileak', 'ileak_err', 'n'))
        output.write_estimator_comparison(w, table, prefits)
        output.write_estimator_vbb_summary(w, slices_by)
    output.write_pixel_comparison(w, table, opts.max_dev)
    fout.Close()
    print(f'\nOutput: {out_path}')


if __name__ == '__main__':
    main()
