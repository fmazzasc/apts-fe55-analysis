"""YAML configuration of a chip: all the keys with their defaults, validation and per-run fit overrides."""
import os
import sys
from argparse import Namespace
from pathlib import Path

from .common import CENTRAL_PIXELS, DEFAULT_APTS_DIR, RESULTS_DIR, pixel_name

CONFIG_DEFAULTS = {  # every key a config may contain, with its default
    'chip_dir': None,           # chip directory with source/ and gain/ (required)
    'fluence': None,            # 1 MeV n_eq/cm^2 (e.g. 1.0e16), 0 = non-irradiated, null = not given
    'output_directory': None,   # cache in <output_directory>/cache, default <chip_dir>/results/fe55_scan
    'output_file': None,        # default results/fe55_scan/<chip>/fe55_<chip>.root
    'apts_dir': None,           # APTS analysis dir of the DAQ repo (default $APTS_ANALYSIS_DIR or the sibling repo)
    'selections': ['seed', 'pixels'],  # seed | seed_cs1 | pixels (= the four central pixels) | pixel_<row><col>
    'runs': {
        'vbb': None,            # only these VBB values (default: all)
        'exclude': [],          # source run names (stem, no .raw) to ignore
    },
    'processing': {             # changing these reprocesses the cached data
        'threshold_mv': 10,
        'signal_extraction_range': [98, 192],
        'safe_calib': False,
        'waveform_start': -2,   # first cached waveform frame, relative to the trigger frame (n_frames_before)
    },
    'fit': {                    # Fe55 spectrum fits, the same for every selection and estimator
        'model': 'emg_ka_kb',   # ka | ka_kb (Gaussians) | cb_ka_kb (low-side Crystal Balls) | emg_ka_kb
        'bin_width': 0.25,      # mV
        'hist_max_mv': 2000,    # upper edge of the spectrum [mV], values above go to the overflow; null = largest value
        'fit_window': [0.88, 1.18],  # fractions of the peak starting value
        'peak_guess': None,     # mV, default automatic
        'peak_search_min': 20,  # mV, automatic search above max(this, 2 * threshold)
        'mean_range': [0.9, 1.1],    # Kalpha mean limits, fractions of the starting value
        'sigma_start': 0.03,         # Kalpha sigma start and limits, fractions of the starting value
        'sigma_range': [0.003, 0.15],
        'kb_ratio_free': False,      # fit the Kbeta/Kalpha mean ratio instead of fixing it to 6.490/5.895
        'kb_ratio_range': [1.05, 1.16],
        'common_sigma': True,        # cb_ka_kb, emg_ka_kb: same sigma for Kbeta (False: scaled by the energy ratio)
        'cb_alpha_start': 1.0,       # cb_ka_kb: tail start [sigma]
        'cb_alpha_range': [0.1, 5.0],
        'cb_alpha_fix': None,        # value to fix it, default free
        'cb_n_start': 5.0,           # cb_ka_kb: tail power
        'cb_n_range': [1.0, 50.0],
        'cb_n_fix': None,
        'emg_beta_start': 1.5,       # emg_ka_kb: mean loss of the exponential tail [sigma]
        'emg_beta_range': [0.1, 30.0],
        'emg_beta_fix': None,
        'emg_step_start': 0.02,      # emg_ka_kb: shelf height x sigma / line area
        'emg_step_range': [0.0, 1.0],
        'emg_step_fix': None,
        'strategy': 1,               # Minuit strategy
        'integrator_eps': 1e-10,     # RooFit numerical integration precision (ROOT default 1e-7 breaks Hesse on emg)
        'background': False,         # first order Chebychev background
        'overrides': [],             # [{vbb:, ireset:, temp:, <any fit key>: value}, ...]
    },
    'recovery': {               # Kalpha amplitude extrapolated back along the discharge ramp (estimator 'recovery')
        'enabled': False,       # run the recovery estimator besides the maximum (CLI: --recovery)
        't_ref_us': -0.125,     # time [us from the trigger frame] the ramp is extrapolated to: mean arrival time
        'window': [1.5, 1.5],   # Kalpha events of the mean pulse: [peak - lo sigma, peak + hi sigma] of the maximum fit
        'min_events': 20,       # minimum number of Kalpha events in a mean pulse
        't_start_us': 0.5,      # first frame of the ramp [us from the trigger frame]
        'n_frames': 4,          # frames of the ramp (at most)
        'min_fraction': 0.5,    # ramp frames must be above this fraction of the maximum of the mean pulse
    },
    'discharge': {              # discharge-curve fit of the mean Kalpha pulses: k, V_T, I_eff, I_leak (with recovery)
        'fit_start': 2,         # first fitted frame after the maximum of the mean pulse
        'vt': 'free',           # free: V_T fitted, fixed to kT/q if the mean pulse is not back at the baseline | fixed
        'thermal_factor': 1.0,  # fixed V_T = factor * kT/q at the measured temperature
    },
    'slices': {
        'min_points': 3,        # slices with fewer measured points are skipped
        'linear_fit': True,     # peak = intercept + slope * x on every slice
    },
    'comparison': {
        'max_dev': 0.15,        # pixel comparison: drop points further than this fraction from the median of the pixels
    },
}
FIT_KEYS = set(CONFIG_DEFAULTS['fit']) - {'overrides'}
RUN_KEYS = ('vbb', 'ireset', 'temp')


def expand_selections(names, where='selections'):
    """['seed', 'pixels'] -> ['seed', 'pixel_11', 'pixel_12', 'pixel_21', 'pixel_22']."""
    valid = {'seed', 'seed_cs1'} | {pixel_name(k) for k in range(len(CENTRAL_PIXELS))}
    out = []
    for n in names:
        for s in ([pixel_name(k) for k in range(len(CENTRAL_PIXELS))] if n == 'pixels' else [n]):
            if s not in valid:
                sys.exit(f'{where}: unknown selection {s!r}, valid: pixels, {", ".join(sorted(valid))}')
            if s not in out:
                out.append(s)
    return out


def _merge(defaults, given, where, path):
    unknown = set(given) - set(defaults)
    if unknown:
        sys.exit(f'{path}: unknown key(s) {sorted(unknown)} in {where or "top level"}')
    out = {}
    for k, d in defaults.items():
        v = given.get(k, d)
        out[k] = _merge(d, v or {}, f'{where}.{k}'.lstrip('.'), path) if isinstance(d, dict) else v
    return out


def load_config(path):
    """Merged config dict (defaults filled in) and an options Namespace with the resolved paths:
    opts.fit, opts.recovery and opts.discharge are Namespaces of their sections, the other sections are flattened."""
    import yaml
    path = Path(path)
    text = path.read_text()
    cfg = _merge(CONFIG_DEFAULTS, yaml.safe_load(text) or {}, '', path)
    if not cfg['chip_dir']:
        sys.exit(f'{path}: chip_dir is required')
    for o in cfg['fit']['overrides']:
        bad = set(o) - FIT_KEYS - set(RUN_KEYS)
        if bad or not set(RUN_KEYS) <= set(o):
            sys.exit(f'{path}: fit override {o} needs vbb, ireset, temp and only fit keys (bad: {sorted(bad)})')
    if cfg['discharge']['vt'] not in ('free', 'fixed'):
        sys.exit(f"{path}: discharge.vt must be free or fixed, got {cfg['discharge']['vt']!r}")

    chip_dir = Path(cfg['chip_dir']).expanduser().resolve()
    odir = Path(cfg['output_directory'] or chip_dir / 'results' / 'fe55_scan').expanduser().resolve()
    opts = Namespace(
        config_path=path.resolve(), config_text=text, chip_dir=chip_dir, cache=odir / 'cache',
        apts_dir=Path(cfg['apts_dir'] or os.environ.get('APTS_ANALYSIS_DIR', DEFAULT_APTS_DIR)).expanduser().resolve(),
        output_file=Path(cfg['output_file']).expanduser().resolve() if cfg['output_file'] else None,
        fluence=None if cfg['fluence'] is None else float(cfg['fluence']),  # YAML reads 1e16 (no dot) as a string
        selections=expand_selections(cfg['selections'], f'{path}: selections'),
        **cfg['runs'], **cfg['processing'], **cfg['slices'], **cfg['comparison'],
        fit=Namespace(**cfg['fit']), recovery=Namespace(**cfg['recovery']), discharge=Namespace(**cfg['discharge']))
    opts.fit.integrator_eps = float(opts.fit.integrator_eps)
    return cfg, opts


def output_file(opts, chip):
    return opts.output_file or RESULTS_DIR / chip / f'fe55_{chip}.root'


def run_options(fit_opts, run):
    """Fit options of one run: the fit section with the matching override applied."""
    o = Namespace(**vars(fit_opts))
    for ov in fit_opts.overrides:
        if all(abs(float(ov[k]) - v) < 1e-6 for k, v in zip(RUN_KEYS, (run.vbb, run.ireset, run.temp_set))):
            for k, v in ov.items():
                if k in FIT_KEYS:
                    setattr(o, k, v)
    return o


def check_apts_dir(apts_dir):
    for s in ('analysis_gain.py', 'apts_decode.py', 'signal_calibration.py', 'signal_extraction.py', 'clusterization.py'):
        if not (apts_dir / s).is_file():
            sys.exit(f'{apts_dir} is not the APTS analysis dir (missing {s}); set apts_dir in the config')
