#!/usr/bin/env python3
"""Methods and formulas of the Fe55 analysis -> docs/fe55_methods.pdf.

    python docs/make_methods_pdf.py [output.pdf]

Requires reportlab, matplotlib (equations rendered with mathtext) and Pillow.
"""
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'fe55_methods.pdf'
TMP = Path(tempfile.mkdtemp(prefix='fe55_methods_'))

ss = getSampleStyleSheet()
BODY = ParagraphStyle('body', parent=ss['BodyText'], fontSize=9.5, leading=14, spaceAfter=4)
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=14, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor('#1f3a5f'))
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=11, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor('#1f3a5f'))
TITLE = ParagraphStyle('title', parent=ss['Title'], fontSize=17, leading=26)
SUB = ParagraphStyle('sub', parent=BODY, alignment=TA_CENTER, textColor=colors.HexColor('#555555'))
CELL = ParagraphStyle('cell', parent=BODY, fontSize=8.3, leading=11, spaceAfter=0)

story = []
n_eq = [0]


def P(text, style=BODY):
    story.append(Paragraph(text, style))


def eq(tex, size=12.5):
    """Display equation rendered by matplotlib mathtext."""
    n_eq[0] += 1
    f = TMP / f'eq{n_eq[0]}.png'
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f'${tex}$', fontsize=size)
    fig.savefig(f, dpi=300, bbox_inches='tight', pad_inches=0.04, transparent=True)
    plt.close(fig)
    w, h = PILImage.open(f).size
    img = Image(str(f), width=w / 300 * 72 * 0.82, height=h / 300 * 72 * 0.82)
    img.hAlign = 'CENTER'
    story.extend([Spacer(1, 2), img, Spacer(1, 4)])


def bullets(items):
    story.append(ListFlowable([ListItem(Paragraph(i, BODY), leftIndent=12) for i in items],
                              bulletType='bullet', start='•', leftIndent=12, bulletFontSize=8))


def table(rows, widths):
    t = Table([[Paragraph(c, CELL) for c in r] for r in rows], colWidths=widths)
    t.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.4, colors.grey), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef5'))]))
    story.extend([t, Spacer(1, 6)])


P('Fe55 Kα peak of APTS vs I<sub>reset</sub>, temperature and V<sub>BB</sub>: methods', TITLE)
P('Analysis code: fe55_scan.py, fe55/, fe55_pulse_scan.py, checks/tref_scan.py', SUB)

P('1. Data and processing', H1)
P('Each source run (fixed V<sub>BB</sub>, I<sub>reset</sub>, set temperature) has a gain run with the same settings, '
  'used for the ADC → mV calibration. The DAQ analysis modules decode, calibrate and extract per pixel and event the '
  'signal (baseline − data, mV), sampled every Δt = 0.25 µs (sampling period 40 × 6.25 ns), with the trigger at frame '
  'n<sub>before</sub> = 100. Time is counted from the trigger frame:')
eq(r't = (\mathrm{frame} - n_{\rm before})\,\Delta t')
bullets(['Baseline: the single frame n<sub>before</sub> − 4 (DC level of the input node). Noise: RMS of the pre-trigger frames.',
         'Maximum estimator: the signal of every pixel at the frame of the matrix-wide maximum within frames [98, 192].',
         'Seed: the largest signal, kept if in the central 2×2 and above 10 mV; cluster size from the neighbours above threshold.',
         'Cache: seed and per-pixel arrays per event, and the waveforms of the four central pixels from t = −0.5 µs '
         '(float16) for the events with a central pixel above threshold.'])
P('Selections: <i>seed</i>, <i>seed_cs1</i> (cluster size 1), <i>pixel_rc</i> (signal of one central pixel in every event).')

P('2. Kα line shape', H1)
P('The spectrum is fitted (binned likelihood, RooFit) around the Kα peak with Kα and Kβ lines; the Kβ mean is fixed '
  'by the energy ratio and the width is common:')
eq(r'\mu_{K\beta} = \frac{6.490}{5.895}\,\mu_{K\alpha}')
P('Each line (model emg_ka_kb) is a Gaussian convolved with a low-side exponential of mean loss βσ '
  '(exponentially modified Gaussian, EMG) plus a flat shelf below the line, with β and S common to both lines:')
eq(r'f(x) = \frac{\lambda}{2}\, e^{\lambda (x-\mu) + \lambda^2\sigma^2/2}\,'
   r'\mathrm{erfc}\!\left(\frac{x-\mu}{\sqrt{2}\sigma} + \frac{\lambda\sigma}{\sqrt{2}}\right)'
   r' + \frac{S}{2\sigma}\,\mathrm{erfc}\!\left(\frac{x-\mu}{\sqrt{2}\sigma}\right),\qquad \lambda = \frac{1}{\beta\sigma}')
bullets(['Free: μ, σ, β, S, N<sub>Kα</sub>, N<sub>Kβ</sub> (6 parameters). β is fixed at its lower limit when compatible with it '
         '(symmetric peak).',
         'The quoted peak is the mode of the Kα line (below μ); its error is half the central 68% interval of the mode '
         'over 200 parameter sets drawn from the fit covariance.',
         'Other models: Gaussians (ka, ka_kb), low-side Crystal Balls (cb_ka_kb), optional linear background.'])
P('The input capacitance follows from the full collection of 1640 e of a Kα photon:')
eq(r'C\,[\mathrm{fF}] = \frac{1640\,e}{A_{K\alpha}} = \frac{262.76}{A_{K\alpha}\,[\mathrm{mV}]}')

P('3. Discharge of the input node', H1)
P('After the charge is collected the node is reset by a constant current that turns off as the voltage V (baseline − signal) '
  'approaches the baseline:')
eq(r'C\,\frac{dV}{dt} = -I_{\rm eff}\left(1 - e^{-V/V_T}\right),\qquad I_{\rm eff} = m\,I_{\rm reset} - I_{\rm leak}')
P('With k = I<sub>eff</sub>/C and V<sub>peak</sub> the value at the reference time t<sub>ref</sub>, the solution is')
eq(r'V(t) = V_T\,\ln\,[1 + (e^{V_{\rm peak}/V_T} - 1) e^{-k (t - t_{\rm ref})/V_T}]')
bullets(['For V &gt;&gt; V<sub>T</sub>: linear discharge V ≈ V<sub>peak</sub> − k (t − t<sub>ref</sub>); near the baseline: '
         'exponential tail with time constant V<sub>T</sub>/k.',
         'V<sub>T</sub> = kT/q for an ideal subthreshold transistor (times a slope factor in practice).',
         'Numerically: V = V<sub>T</sub> log(1 + e<super>u</super>), u = a + ln(1 − e<super>−a</super>) − k(t − t<sub>ref</sub>)/V<sub>T</sub>, '
         'a = V<sub>peak</sub>/V<sub>T</sub>, and ∂V/∂V<sub>peak</sub> = σ(u)/(1 − e<super>−a</super>) with σ the logistic function.'])
P('The maximum is sampled about 0.25 µs after the trigger frame, after part of the pulse has already been discharged: '
  'about k (t<sub>max</sub> − t<sub>a</sub>), with t<sub>a</sub> the arrival time. This loss grows with k, i.e. with '
  'I<sub>reset</sub>, and lowers the maximum-estimator peak at large I<sub>reset</sub>.')

P('4. Recovery estimator (linear ramp)', H1)
P('Just after the maximum the pulse is still far from the baseline, so it discharges along a straight line; extrapolating '
  'it back to the arrival time of the charge recovers the part already discharged when the maximum is sampled:')
eq(r'V(t) = V_{\rm peak} - k\,(t - t_{\rm ref}),\qquad t_{\rm ref} = -0.125\ \mu\mathrm{s}')
P('<b>Reference time t<sub>ref</sub> = −0.125 µs</b> (standard procedure). The trigger comes from the signal itself: '
  'the mean Kα pulse is still at the baseline at t = −0.25 µs and already at about 80% of its amplitude at t = 0, so the '
  'charge arrives within the sampling period before the trigger frame. The sampling clock is not synchronised with the '
  'hit, so the arrival time is uniform in [−Δt, 0] and its mean is −Δt/2 = −0.125 µs:')
eq(r't_{\rm ref} = -\frac{\Delta t}{2} = -0.125\ \mu\mathrm{s},\qquad '
   r'\langle V_{\rm peak}\rangle = Q\quad\mathrm{for\ every}\ k')
bullets(['Extrapolating to the trigger frame (t<sub>ref</sub> = 0) instead loses k·0.125 µs on average: a bias that grows with '
         'I<sub>reset</sub> and leaves a negative slope of the peak vs I<sub>reset</sub>.',
         'The choice is a priori (from the sampling, not fitted); the crossing time of the ramps of the different '
         'I<sub>reset</sub> (section 5) is the independent check.',
         'Not removed: the event-to-event spread of the arrival time, which adds about k Δt/√12 = 0.072 µs · k to the line '
         'width (about 3 mV at k = 40 mV/µs), as for the maximum estimator.'])
P('<b>Ramp of the mean pulse</b> (per run and central pixel): mean waveform of the Kα events (seed in that pixel, seed '
  'amplitude within [peak − 1.5σ, peak + 1.5σ] of the maximum-estimator fit of the pixel, else of the seed), fitted with a '
  'weighted straight line on the first n<sub>frames</sub> = 4 frames from t<sub>start</sub> = 0.5 µs (0.5, 0.75, 1.0, 1.25 µs), '
  'stopping at the first frame below half of the maximum (fast discharges keep fewer frames, at least 2). Errors are scaled '
  'by √(χ²/ndf) when it exceeds 1. This gives the slope k and the V<sub>peak</sub> of the mean pulse.')
P('<b>Per event</b>: the same frames of each pulse, with the slope fixed to the one of the mean pulse of its pixel:')
eq(r'V_{\rm peak} = \frac{1}{n}\sum_{i=1}^{n} \left(y_i + k\,(t_i - t_{\rm ref})\right)')
P('Fixing k keeps the per-event noise low (one free parameter averaged over n frames). The V<sub>peak</sub> values form the '
  'recovery spectrum of each selection, fitted with the same line shape. Seed selections use the ramp of the seed pixel; pixel '
  'selections contain the events with that pixel above threshold. Events of a pixel without a ramp get no value (excluded and '
  'reported).')
P('<b>Discharge curve</b> (discharge study only): the mean pulse is also fitted with the model of section 3 from 2 frames '
  'after its maximum until it is back below max(2 mV, 5% of the maximum), or to the end of the acquisition, with '
  'V<sub>peak</sub>, k and V<sub>T</sub> free; V<sub>T</sub> is only constrained by the exponential tail and is fixed to kT/q '
  '(measured temperature) when the pulse does not get back to the baseline. Its k gives I<sub>eff</sub>.')
P('<b>I<sub>eff</sub> and leakage</b>: I<sub>eff</sub> = k C with C from the recovery Kα peak of the pixel (else the ramp '
  'V<sub>peak</sub>); I<sub>eff</sub> vs I<sub>reset</sub> at fixed temperature is fitted with a line, giving the mirror factor m '
  'and I<sub>leak</sub> = −intercept. The leakage current of a reverse-biased junction is expected to scale as')
eq(r'I_{\rm leak} \propto T^2\, e^{-E_g/2k_BT}')

P('5. Arrival-time check (checks/tref_scan.py)', H1)
P('In the linear part of the discharge the mean Kα pulse of run i (one pixel, V<sub>BB</sub> and temperature) is a ramp '
  'with A<sub>i</sub> = V<sub>peak</sub> and k<sub>i</sub> from its ramp fit:')
eq(r'V_i(t) = A_i - k_i\,(t - t_{\rm ref,0})')
P('If the I<sub>reset</sub> dependence of the maximum is only the charge discharged before the sampling, all the ramps start '
  'from the same amplitude P at the arrival time t*, i.e. they cross in one point. A common crossing means')
eq(r'A_i = P + k_i\,(t^* - t_{\rm ref,0})')
P('so a straight-line fit of A<sub>i</sub> vs k<sub>i</sub> gives t* (slope) and P (intercept), with errors')
eq(r'\sigma_i^2 = \sigma_{A,i}^2 + (t^*-t_{\rm ref,0})^2\,\sigma_{k,i}^2 - 2\,(t^*-t_{\rm ref,0})\,\mathrm{cov}(A_i,k_i)')
P('(iterated). Its χ²/ndf (three or more currents) tests whether the ramps meet in one point; the crossings of each pair of '
  'ramps are listed too. t* must be the same for all pixels, temperatures, V<sub>BB</sub> and chips. Cross-check: the time at '
  'which the I<sub>reset</sub> slope of the recovery Kα peaks vanishes when each peak is moved along its ramp,')
eq(r'P(t_{\rm ref}) = P_0 - k\,(t_{\rm ref} - t_{\rm ref,0})')

P('6. Results: validation of t<sub>ref</sub> = −0.125 µs', H1)
P('Crossing time t* of the ramps of the different I<sub>reset</sub> (weighted mean over the four central pixels and the '
  'temperatures; error statistical only) and, in brackets, the cross-check from the recovery Kα peaks. All chips and '
  'V<sub>BB</sub> agree with −0.125 µs within a few 10 ns; B03 at 3.6 V arrives earlier.')
table([['Chip (fluence, 1 MeV n<sub>eq</sub>/cm²)', 'V<sub>BB</sub> = 3.6 V', '4.0 V', '4.8 V'],
       ['AF10G_W16S6B04 (not given)', '−0.097 ± 0.003 (−0.114)', '−0.094 ± 0.003 (−0.110)', '−0.100 ± 0.003 (−0.118)'],
       ['AF10P5_W22S7B04 (10<super>15</super>)', '−0.117 ± 0.004 (−0.125)', '−0.116 ± 0.004 (−0.112)', '−0.122 ± 0.003 (−0.128)'],
       ['AF10P5_W22S7B03 (5×10<super>15</super>)', '−0.167 ± 0.005 (−0.194)', '−0.140 ± 0.005 (−0.139)', '−0.109 ± 0.005 (−0.130)']],
      [5.5 * cm, 3.7 * cm, 3.7 * cm, 3.7 * cm])
P('Slope of the seed Kα peak vs I<sub>reset</sub> [mV/µA], weighted mean over the temperatures (3 for AF10G, 4 for the '
  'others): maximum estimator, recovery extrapolated to the trigger frame, and recovery at t<sub>ref</sub> = −0.125 µs.')
table([['Chip', 'V<sub>BB</sub> [V]', 'maximum', 'recovery, t<sub>ref</sub> = 0', 'recovery, t<sub>ref</sub> = −0.125 µs'],
       ['AF10G_W16S6B04', '3.6', '−12.1 ± 0.1', '−4.3 ± 0.2', '+0.3 ± 0.1'],
       ['', '4.0', '−12.1 ± 0.1', '−4.2 ± 0.2', '+0.7 ± 0.2'],
       ['', '4.8', '−13.0 ± 0.1', '−4.7 ± 0.2', '+0.1 ± 0.1'],
       ['AF10P5_W22S7B04', '3.6', '−4.1 ± 0.1', '−1.4 ± 0.1', '+0.3 ± 0.1'],
       ['', '4.0', '−5.3 ± 0.1', '−1.6 ± 0.1', '+0.5 ± 0.1'],
       ['', '4.8', '−7.2 ± 0.1', '−2.7 ± 0.1', '−0.1 ± 0.1'],
       ['AF10P5_W22S7B03', '3.6', '−11.2 ± 0.3', '−6.4 ± 0.3', '−2.1 ± 0.3'],
       ['', '4.0', '−10.8 ± 0.2', '−4.8 ± 0.2', '−0.3 ± 0.2'],
       ['', '4.8', '−11.2 ± 0.2', '−4.5 ± 0.2', '+0.1 ± 0.2']],
      [3.9 * cm, 2.0 * cm, 3.0 * cm, 3.6 * cm, 4.1 * cm])
bullets(['At t<sub>ref</sub> = −0.125 µs the I<sub>reset</sub> dependence of the Kα peak is removed to within ±1 mV/µA '
         '(94–98% of the slope of the maximum estimator), except B03 at V<sub>BB</sub> = 3.6 V.',
         'The residual follows the deviation of t* from −0.125 µs: slightly positive where t* ≈ −0.10 µs (AF10G), negative '
         'where t* ≈ −0.17 µs (B03 at 3.6 V, slower collection at low bias at the highest fluence).',
         'W22S7B02 (10<super>16</super>) is not analysed with the recovery estimator (no usable signal); W02S4B01 has a single '
         'I<sub>reset</sub>.'])

P('7. Output of fe55_scan.py', H1)
table([['Directory', 'Content'],
       ['info/, tables/', 'config, fluence, run list; TTrees peaks_&lt;selection&gt;_&lt;estimator&gt;, ramps, discharge, ileak'],
       ['&lt;sel&gt;/&lt;est&gt;/VBB&lt;v&gt;/', 'spectrum fits (all, shapes, per slice), h2 maps vs I<sub>reset</sub> and T, '
        'slices with linear fits'],
       ['&lt;sel&gt;/&lt;est&gt;/summary/', 'slices of all V<sub>BB</sub> overlaid, slopes vs V<sub>BB</sub>'],
       ['&lt;sel&gt;/baseline/', 'per-event baseline fits, noise, maps and slices'],
       ['discharge/VBB&lt;v&gt;/', 'mean pulses with ramp and discharge-curve fits, overlays, k, V<sub>T</sub>, I<sub>eff</sub>, I<sub>leak</sub>'],
       ['comparison/pixels/', 'peak vs I<sub>reset</sub> of the four pixels and the seed, slope vs T'],
       ['comparison/estimators/', 'maximum (open, dashed) vs recovery (full, solid) vs ramp V<sub>peak</sub> of the mean pulse, slope vs T'],
       ['summary/', 'I<sub>reset</sub> and T slopes vs V<sub>BB</sub>, both estimators']], [4.2 * cm, 12.3 * cm])

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title='Fe55 analysis methods').build(story)
print(f'Output: {OUT}')
