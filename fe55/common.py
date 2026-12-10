"""Constants, paths and small helpers shared by all the Fe55 scripts."""
import math
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ANALYSIS_DIR / 'results' / 'fe55_scan'  # one subdirectory per chip
DEFAULT_APTS_DIR = ANALYSIS_DIR.parent / 'apts-dpts-ce65-daq-software' / 'analysis' / 'apts'

KB_OVER_KA = 6.490 / 5.895  # Mn Kbeta1 / Kalpha (intensity-weighted Kalpha1,2) energy ratio
FE55_ELECTRONS = 1640       # electrons of a fully collected Mn Kalpha photon
ELECTRON_FC = 1.602176634e-4  # elementary charge [fC]
FE55_CHARGE_FC = FE55_ELECTRONS * ELECTRON_FC  # C [fF] = 1000 * FE55_CHARGE_FC / amplitude [mV]

CENTRAL_PIXELS = ((1, 1), (1, 2), (2, 1), (2, 2))  # (row, col), 0-based as the clusterization seed_index
ESTIMATORS = ('maximum', 'recovery')


def pixel_name(k):
    """Selection name of central pixel k (index in CENTRAL_PIXELS)."""
    r, c = CENTRAL_PIXELS[k]
    return f'pixel_{r}{c}'


def thermal_mv(temp_c):
    """kT/q [mV] at temp_c [deg C]."""
    return 1000 * 1.380649e-23 * (temp_c + 273.15) / 1.602176634e-19


def capacitance_ff(amplitude_mv, amplitude_err=0.):
    """Input capacitance [fF] from the Kalpha amplitude [mV] (full collection of 1640 e) and its error."""
    c = 1000 * FE55_CHARGE_FC / amplitude_mv
    return c, c * amplitude_err / amplitude_mv


def num(v):
    """Number for object names: 0.05 -> 0p05, -25 -> m25."""
    return f'{v:g}'.replace('-', 'm').replace('.', 'p')


def fluence_label(fluence):
    """ROOT latex of the fluence (1 MeV n_eq/cm^2), '' if not given."""
    if fluence is None:
        return ''
    f = float(fluence)
    if f == 0:
        return 'non-irradiated'
    e = int(math.floor(math.log10(f)))
    m = f / 10 ** e
    return (f'{m:g}#times' if abs(m - 1) > 1e-9 else '') + f'10^{{{e}}} 1 MeV n_{{eq}}/cm^{{2}}'


def chip_title(chip, fluence):
    lab = fluence_label(fluence)
    return f'{chip} ({lab})' if lab else chip
