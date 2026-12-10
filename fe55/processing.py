"""Raw data -> cached per-event arrays, with the modules of the APTS analysis directory of the DAQ repository.

Per source run:
    analysis_gain.analysis_gain           gain run -> ADC-to-mV calibration (*_analysed.npz)
    apts_decode.raw_to_npy                decoding
    signal_calibration.signal_calibration ADC -> mV
    signal_extraction.signal_extraction   per-pixel signal: baseline - data at the frame of the matrix maximum
    clusterization.clusterization         seed = largest signal, kept if in the central 2x2 and above threshold
Cache (<cache>/), every other intermediate file is deleted:
    seeds/<run>_seed.npz           seed, cluster_size, seed_index, per-pixel signal and baseline per event, noise
    waveforms/<run>_waveforms.npz  waveforms (baseline - data, mV, float16) of the four central pixels of the events
                                   with a central pixel above threshold, from waveform_start frames after the trigger
    results/gain/<gain run>_analysed.npz
No ROOT here: these functions run in worker processes.
"""
import json
import shutil
import sys
import traceback
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import get_context

import numpy as np

from .common import CENTRAL_PIXELS

FLOAT16_MAX = 6.0e4


def setup_apts_modules(apts_dir):
    roots = [str(apts_dir)] + [str(p) for p in apts_dir.parents if (p / 'mlr1daqboard').is_dir()][:1]
    for p in reversed(roots):
        if p not in sys.path:
            sys.path.insert(0, p)
    import matplotlib
    matplotlib.use('Agg')


@contextmanager
def no_figure_files():
    """analysis_gain always saves a control-plot pdf: only the npz is wanted."""
    import matplotlib.figure
    import matplotlib.pyplot as plt
    saved_fig, saved_plt = matplotlib.figure.Figure.savefig, plt.savefig
    matplotlib.figure.Figure.savefig = lambda *a, **k: None
    plt.savefig = lambda *a, **k: None
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig, plt.savefig = saved_fig, saved_plt
        plt.close('all')


def gain_npz_path(cache, gain_raw):
    return cache / 'results' / 'gain' / (gain_raw.stem + '_analysed.npz')


def seed_path(cache, run):
    return cache / 'seeds' / (run.stem + '_seed.npz')


def waveform_path(cache, run):
    return cache / 'waveforms' / (run.stem + '_waveforms.npz')


def processing_settings(opts):
    return dict(threshold_mv=opts.threshold_mv, safe_calib=opts.safe_calib, waveform_start=int(opts.waveform_start),
                signal_extraction_range=[int(v) for v in opts.signal_extraction_range])


def process_gain(gain_raw, cache, apts_dir, safe_calib, redo):
    setup_apts_modules(apts_dir)
    import analysis_gain
    npz = gain_npz_path(cache, gain_raw)
    if npz.is_file() and not redo:
        return npz
    with no_figure_files():
        analysis_gain.analysis_gain(Namespace(output_directory=str(cache), file_calibration_directory=str(gain_raw.parent),
                                              input_file=gain_raw.name, safe_calib=safe_calib, interp_plots=False))
    for suffix in ('_decoded.npy', '_interp_coeffs.csv'):
        (npz.parent / (gain_raw.stem + suffix)).unlink(missing_ok=True)
    if not npz.is_file():
        raise RuntimeError(f'Gain analysis failed for {gain_raw}')
    return npz


def is_cached(cache, run, settings):
    f = seed_path(cache, run)
    if not (f.is_file() and waveform_path(cache, run).is_file()):
        return False
    with np.load(f) as d:
        return json.loads(str(d['settings'])) == settings


def process_source(run, cache, apts_dir, opts):
    """Decode, calibrate, extract and clusterise one source run, cache the per-event arrays."""
    settings = processing_settings(opts)
    if not opts.redo and is_cached(cache, run, settings):
        return seed_path(cache, run)
    setup_apts_modules(apts_dir)
    import apts_decode
    import clusterization
    import signal_calibration
    import signal_extraction
    from mlr1daqboard import Carrier

    work = cache / 'work' / run.stem
    work.mkdir(parents=True, exist_ok=True)
    try:
        npy = work / (run.stem + '.npy')
        shutil.copy(run.raw.with_suffix('.json'), npy.with_suffix('.json'))
        apts_decode.raw_to_npy(str(run.raw), str(npy), Carrier(run.chip).mapping)
        common = dict(file_in=str(npy), directory=str(work))
        signal_calibration.signal_calibration(Namespace(**common, file_calibration=str(gain_npz_path(cache, run.gain_raw)),
                                                        safe_calib=opts.safe_calib))
        se = signal_extraction.signal_extraction(Namespace(**common, no_calib=False, baseline_mean=False,
                                                           signal_extraction_range=settings['signal_extraction_range']))
        cl = clusterization.clusterization(Namespace(**common, threshold_kind='mv', threshold_value=opts.threshold_mv,
                                                     beam_test=False))
        baseline, rms, signal = se['baseline'], se['rms'], se['signal']
        meta = json.loads(run.raw.with_suffix('.json').read_text())
        n_before = int(meta['n_frames_before'])
        first = n_before + int(opts.waveform_start)
        rows, cols = np.array(CENTRAL_PIXELS).T
        events = np.flatnonzero(signal[:, 1:3, 1:3].max(axis=(1, 2)) > opts.threshold_mv)
        wf = se['data_centered'][events][:, rows, cols, first:]  # (event, pixel, frame)
        del se
        waveform_path(cache, run).parent.mkdir(parents=True, exist_ok=True)
        np.savez(waveform_path(cache, run), events=events.astype(np.int32),
                 waveforms=np.clip(wf, -FLOAT16_MAX, FLOAT16_MAX).astype(np.float16),
                 t_us=((np.arange(first, first + wf.shape[-1]) - n_before) * float(meta['sampling_period']) * 0.00625),
                 pixels=np.array(CENTRAL_PIXELS), settings=json.dumps(settings))
        out = seed_path(cache, run)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, seed=cl['seed'], cluster_size=cl['cluster_size'], seed_index=cl['seed_index'],
                 settings=json.dumps(settings),
                 baseline_ev=baseline[:, 1:3, 1:3].mean(axis=(1, 2)).astype(np.float32),  # per event, central 2x2
                 noise_px=rms.mean(0),
                 signal_px=signal.astype(np.float32), baseline_px=baseline.astype(np.float32))  # (event, row, col)
    finally:
        if not opts.keep_intermediate:
            shutil.rmtree(work, ignore_errors=True)
    return out


def load_seeds(cache, run):
    with np.load(seed_path(cache, run)) as d:
        out = {k: d[k] for k in d.files}
    out['threshold_mv'] = json.loads(str(out.pop('settings')))['threshold_mv']
    return out


def load_waveforms(cache, run):
    with np.load(waveform_path(cache, run)) as d:
        return dict(events=d['events'], waveforms=d['waveforms'], t_us=d['t_us'])


def run_pool(func, items, jobs, label, name=str):
    """func(item) in parallel worker processes: {item: result or the exception}."""
    results = {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context('fork')) as pool:
        futures = {pool.submit(func, it): it for it in items}
        for i, fut in enumerate(as_completed(futures), 1):
            it = futures[fut]
            try:
                results[it] = fut.result()
                print(f'[{label} {i}/{len(items)}] done: {name(it)}', flush=True)
            except Exception as e:
                traceback.print_exception(e)
                print(f'[{label} {i}/{len(items)}] FAILED: {name(it)}: {e}', flush=True)
                results[it] = e
    return results
