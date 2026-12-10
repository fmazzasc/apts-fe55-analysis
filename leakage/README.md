# APTS leakage scans

Run from the parent `apts-analysis` directory using a Python interpreter that matches the ROOT installation. The scripts require PyROOT with RooFit, NumPy and the decoder from the sibling DAQ repository. Homebrew ROOT on this machine uses Python 3.15. The command below puts its NumPy ahead of the DAQ dependencies available in the existing Python 3.12 environment.

```bash
export PYTHONPATH="/opt/homebrew/lib/python3.15/site-packages:$PWD/.venv/lib/python3.12/site-packages:$PWD/../apts-dpts-ce65-daq-software"
data=../almira_data/AF10G_W16S6B04
out=leakage/results/AF10G_W16S6B04

/opt/homebrew/bin/python3 leakage/fit_leakage_baseline.py "$data" --raw-gain --output "$out/baseline_scan.root"
/opt/homebrew/bin/python3 leakage/fit_leakage_pulses.py "$data" --output "$out/pulse_scan.root"
```

| ROOT file | Directory | Canvases |
| --- | --- | --- |
| `baseline_scan.root` | `adc_vs_vreset` | Mean ADC baseline histogram and calibration spline for each central pixel and acquisition. |
| `baseline_scan.root` | `pretrigger_baseline_fits` | Pretrigger mean ADC versus programmed reset current with the logarithmic fit. |
| `baseline_scan.root` | `leakage_vs_temperature` | Signed leakage-to-mirror-factor estimates at fixed Vreset. |
| `pulse_scan.root` | `fe55_fits` | Kα seed histograms with the Gaussian plus Chebychev fit. |
| `pulse_scan.root` | `recovery_fits` | Each `mean_fit` histogram with its fitted recovery function. |
| `pulse_scan.root` | `qa_fixed_temperature` | Mean pulses for different reset currents at the same temperature step. |
| `pulse_scan.root` | `qa_fixed_ireset` | Mean pulses for different copper temperatures at the same reset current. |
| `pulse_scan.root` | `effective_current_vs_ireset` | One panel per central pixel with the measured temperatures overlaid. Lines cover the accepted fit range. |
| `pulse_scan.root` | `leakage_vs_temperature` | Pulse-derived leakage in pA at fixed Vreset. |

Each file holds canvases in these directories. Open either file with `root -l "$out/baseline_scan.root"` or `root -l "$out/pulse_scan.root"`. From the ROOT prompt, `new TBrowser` lets you browse the canvases.

## Baseline scan

The gain sweep records ADC baselines at many Vreset settings. A cubic spline over the increasing branch supplies the local calibration slope `g = dADC/dVreset`. The gain canvases show the full sweep and its calibration. The leakage fit takes baselines at the configured operating Vreset, 500 mV for this run. Use `--vreset` to select a single other measured voltage. A voltage enters the fit when its local gain is positive and at least 80% of the gain at the operating point. `--min-relative-gain` controls that threshold.

RooFit fits the ADC baselines across programmed reset currents, with pixel, substrate bias, and Vreset held fixed:

```text
ADC(I) = A + g (kBT/q) log(1 - R/I)
R = Ileak / m
```

The baseline method gives `Ileak / m` in the same units as the programmed DAC current. The supplied file uses `--raw-gain` so the point errors come from event sampling and malformed events are skipped within their original Vreset step. Cached gain summaries give mean ADC without event-level uncertainties. The pretrigger cross-check averages ADC samples before charge injection and fits their means across reset currents at the pulse acquisition voltage.

## Pulse scan

The existing voltage-calibrated Fe-55 seed spectra supply the Kα amplitudes. RooFit fits them with `RooGaussian` plus a first-order `RooChebychev` background in an extended binned `RooAddPdf`. The capacitance is `C = 1640 e / ΔV`. Multiple Fe-55 measurements at the same pixel and operating point share one mean capacitance for the recovery fits.

After conversion through the inverse gain spline, RooFit fits Schledewitz Eq. 5.13 to the mean baseline-subtracted recovery. The fit starts two frames after the minimum and ends near the baseline. The recovery canvas shows the mean waveform and the fitted function over the fit interval. The QA overlays hold pixel, substrate bias, Vreset, and injection voltage fixed. The legends give the measured copper-plate temperature of each trace. The fixed-temperature comparison groups acquisitions by temperature setpoint and labels the reset current of each trace. RooFit uses `RooPolyVar` for the effective-current line in Eq. 5.18:

```text
Ieff = m Ireset,set − Ileak
```

The negative intercept gives leakage in pA. All waveforms here were recorded at 500 mV. A pulse-derived voltage dependence would require pulse and capacitance measurements at several operating voltages. The gain sweep supplies a static calibration at those voltages. The pulse script applies a 30 pA effective-current cut by default. `--min-currents 5` applies the thesis's minimum current count. `--vh` selects the injected-pulse voltage, which defaults to the highest recorded VH.

The logarithmic baseline and softplus recovery equations are evaluated with `RooFormulaVar`. Their data and the effective-current line use RooFit χ² fits with response errors. The preset gain and voltage transfer functions come from the spline calibration.

Both analyses use zero-based central pixels and the measured copper-plate temperature. They use the nominal temperature to match current points and plot the mean of their measured temperatures. Open markers denote two-current estimates, which have zero residual degrees of freedom. Signed values remain visible. The formal sampling errors leave follower offset drift and gain systematics unaccounted for.

[David Schledewitz, Characterization of APTS, §§4.2, 4.7 and Chapter 5](https://www.physi.uni-heidelberg.de/Publications/MasterThesis_DavidSchledewitz.pdf)

## Fine reset-current run with external Fe-55 calibration

The run under `almira_data/leakage/AF10G_W16S6B04` has 13 reset currents from 0.3 to 1.5 µA at six temperature setpoints and VBB = 3.6 V. It contains gain and injected-pulse acquisitions. To reuse the earlier Fe-55 spectra, run from the parent `apts-analysis` directory with the Python environment above:

```bash
data=../almira_data/leakage/AF10G_W16S6B04
source=../almira_data/AF10G_W16S6B04
out=leakage/results/AF10G_W16S6B04/20261124_151720

/opt/homebrew/bin/python3 leakage/fit_leakage_baseline.py "$data" --raw-gain --output "$out/baseline_scan.root"
/opt/homebrew/bin/python3 leakage/fit_leakage_pulses.py "$data" --source-chip-dir "$source" --min-currents 5 --output "$out/pulse_scan.root"
```

`--source-chip-dir` uses the earlier chip directory to locate the Fe-55 analysis results and their temperature logs. For each pixel it matches the chip, VBB, Vreset, front-end biases and mux setting, then averages the fitted capacitance across the source temperature steps. The same capacitance scales all reset-current points for that pixel. The scale uncertainty combines the typical source-calibration error and the observed spread across temperature steps in quadrature. Applying that constant to cooler temperatures assumes the capacitance remains stable there. Without `--source-chip-dir`, the pulse fitter matches the Fe-55 and pulse temperature setpoints.

`--gain-results` can reuse the same gain summaries between analyses. If the gain NPZ includes `baseline_sem_adc` from the raw events, the baseline fit uses those errors. The recovery canvases label the capacitance applied to each waveform.
