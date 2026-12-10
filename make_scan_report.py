#!/usr/bin/env python3
"""Collect APTS scan plots and configuration into a bookmarked PDF.

Requires PyMuPDF: python3 -m pip install pymupdf
Example:
  python3 make_scan_report.py /data/chip --output_directory /path/to/analysis
  python3 make_scan_report.py /data/chip --config scan.yml -o report.pdf

chip_dir is the acquisition directory; --output_directory is the same root
passed to run_vbb_scan_analysis.py (containing results/). No analysis is rerun.
PDF plots retain their vector content. PNG/JPEG plots are embedded unchanged.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import textwrap

try:
    import pymupdf as fitz
except ImportError:
    sys.exit('Missing PyMuPDF. Install it with: python3 -m pip install pymupdf')


NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'
VBB_RE = re.compile(r'(?:^|_)VBB(' + NUMBER + r')(?=_|$)', re.I)
THRESHOLD_RE = re.compile(r'_(' + NUMBER + r')V_Temp', re.I)
IMAGE_TYPES = {'.pdf': 0, '.png': 1, '.jpg': 2, '.jpeg': 3}
BLUE = (0.10, 0.24, 0.36)
GRAY = (0.35, 0.39, 0.43)

# Ordered prefixes: specific names must precede more general ones.
CAPTIONS = [
    ('summary_vs_vbb', 'Scan summary', 'Signal, noise, charge-collection estimator, capacitance and cluster size versus substrate bias. Compare the operating points across the scan.'),
    ('test_pulsing', 'Acquisition: pulsing QA', 'Injected-pulse waveforms and/or amplitude, baseline and noise distributions. Check pulse response, pixel uniformity and noise before interpreting source data.'),
    ('threshold_scan', 'Acquisition: threshold scan', 'Trigger rate versus discriminator threshold, with a zoom around the selected operating point. Check the threshold chosen for the target noise-trigger rate.'),
    ('Seed_signals_4_central_pixels', 'Seed spectra', 'Seed-amplitude spectra for the four central pixels and their combination. Compare pixel responses and the fitted source peaks or beam-test signal distribution.'),
    ('Matrix_Seed1Cluster', 'Matrix and single-pixel clusters', 'The 3x3 matrix sum is compared with seeds from cluster-size-one events. This tests charge recovery relative to events concentrated in one pixel.'),
    ('Matrix_Seed', 'Matrix and seed spectra', 'Inclusive seed and 3x3 matrix-sum spectra. Summing neighbouring pixels recovers shared charge but also adds noise.'),
    ('Seed_All_Clusters', 'Seed spectra by cluster size', 'Seed spectra stacked for cluster sizes 1-4. Shows how charge sharing affects seed amplitude; larger clusters are not included in this stack.'),
    ('Matrix_All_Clusters', 'Matrix spectra by cluster size', '3x3 matrix-sum spectra stacked for cluster sizes 1-4. Check whether different sharing topologies recover a common total signal.'),
    ('Cluster_Size', 'Cluster size', 'Normalized number of connected above-threshold pixels around a central seed. Quantifies charge sharing at the configured threshold.'),
    ('RMS_p2p', 'Baseline fluctuations', 'Per-pixel pre-trigger RMS, peak-to-peak and baseline distributions. Identify noisy channels and large excursions.'),
    ('Noise', 'Noise and baselines', 'Per-pixel noise-sample and baseline distributions. Compare noise widths, tails and offsets; noise samples differ from waveform RMS.'),
    ('Neighbours_seed', 'Neighbour and seed correlation', 'Sum of all non-seed pixel signals versus seed amplitude. Shows charge sharing and correlated signals across the matrix.'),
    ('frame_frame_max', 'Relative signal timing', 'Channel-maximum frame minus event-maximum frame. Check relative delays that can affect amplitudes sampled at a common frame.'),
    ('Frames', 'Signal timing', 'Per-pixel maximum-signal frame distributions for hits and seeds. Check trigger alignment and the signal-extraction window.'),
    ('HitMaps', 'Hit and seed maps', 'Above-threshold hit counts and seed counts across the 4x4 array. Check illumination, hot/dead pixels and trigger biases.'),
    ('Signal_', 'Single-event inspection', 'One event: spatial signal map and all pixel waveforms. Inspect pulse shape, timing, sharing and artifacts.'),
    ('ev_', 'Waveform sample', 'All pixel waveforms over a selected event range. Check event-to-event consistency and unusual pulses.'),
    ('Compare_all_hist', 'Seed comparison', 'Normalized seed spectra overlaid across runs. Compare peak positions, widths and tails.'),
    ('Compare_all_matrix', 'Matrix comparison', 'Normalized matrix-sum spectra across runs. Compare collected signal and summed-signal resolution.'),
    ('Compare_all_cluster', 'Cluster comparison', 'Cluster-size distributions across runs. Compare sharing at the selected thresholds.'),
    ('Compare_all_noise', 'Noise comparison', 'Noise distributions across runs. Compare widths and non-Gaussian tails.'),
    ('Compare_all_baseline', 'Baseline comparison', 'Baseline distributions across runs. Compare offsets and stability.'),
    ('Compare_all', 'Operating-point comparison', 'Signal, capacitance, charge collection, sharing and noise trends across runs. Inspect the tradeoffs between operating conditions.'),
]


def describe(path):
    name = path.stem
    if '_control_plot' in name:
        return 'Gain calibration', 'Baseline and its derivative versus reset voltage for all pixels. Check response gain, uniformity, nonlinear regions and discontinuities.'
    if '_calibplots' in name:
        return 'Calibration interpolation', 'Inverse calibration curves per pixel, with interpolation overlaid. Check the ADC-to-input-voltage mapping and extrapolation.'
    if 'vh_scan' in str(path).lower() or re.search(r'_(Linear|Soft_knee)(?:_all_pixels)?$', name):
        model = 'smooth two-slope' if 'Soft_knee' in name else 'linear'
        scope = 'Mean over all pixels' if '_all_pixels' in name else 'Individual pixel means'
        return 'Pulse-voltage response', f'{scope} versus injected pulse voltage, with a {model} fit and residuals. Check response slopes and departures from linearity.'
    for prefix, title, caption in CAPTIONS:
        if name.lower().startswith(prefix.lower()):
            return title, caption
    return 'Additional scan plot', f'Additional output from {path.parent.name}: {path.stem}. Refer to the plot axes and legend for the measured quantities.'


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def vbb_for(path, root):
    # Filename tags take precedence; ancestor tags cover generic plot names.
    for part in reversed(path.relative_to(root).parts):
        match = VBB_RE.search(part) or VBB_RE.search(Path(part).stem) or THRESHOLD_RE.search(part)
        if match:
            return round(float(match.group(1)), 9)
    sidecar = path.with_suffix('.json')
    if sidecar.is_file():
        try:
            value = read_json(sidecar).get('vbb')
            if value is not None and math.isfinite(float(value)):
                return round(float(value), 9)
        except (ValueError, TypeError, OSError, AttributeError):
            pass
    return None


def is_report(path):
    if path.suffix.lower() != '.pdf':
        return False
    if re.search(r'report|scan_results', path.stem, re.I):
        return True
    try:
        with fitz.open(path) as doc:
            return doc.metadata.get('creator') == 'make_scan_report.py'
    except Exception:
        return False  # Rendering will report corrupt inputs explicitly.


def discover(chip_dir, results_dir, output):
    candidates = {}
    for root, acquisition in [(chip_dir, True), (results_dir, False)]:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
                continue
            if acquisition and 'results' in path.relative_to(root).parts:
                continue
            if path.resolve() == output or is_report(path):
                continue
            # PDF and PNG exports of the same figure are counted only once.
            key = path.with_suffix('').resolve()
            old = candidates.get(key)
            if old and IMAGE_TYPES[old[0].suffix.lower()] <= IMAGE_TYPES[path.suffix.lower()]:
                continue
            candidates[key] = (path, root, acquisition)
    items = []
    for path, root, acquisition in candidates.values():
        title, caption = describe(path)
        if acquisition:
            stage = 'Acquisition QA'
        elif 'gain' in path.relative_to(root).parts:
            stage = 'Gain calibration'
        elif 'vh_scan' in path.relative_to(root).parts:
            stage = 'Pulse-voltage scan'
        elif 'Data_Quality' in path.parts:
            stage = 'Source data quality'
        elif 'Analysis' in path.parts:
            stage = 'Source analysis'
        else:
            stage = 'Other results'
        items.append(dict(path=path, vbb=vbb_for(path, root), stage=stage,
                          title=title, caption=caption))
    order = ['Acquisition QA', 'Gain calibration', 'Pulse-voltage scan',
             'Source data quality', 'Source analysis', 'Other results']
    return sorted(items, key=lambda x: (order.index(x['stage']), str(x['path'])))


def wrapped(text, width):
    # Built-in PDF fonts: JSON uses escapes, other metadata uses safe replacements.
    text = text.encode('latin-1', 'backslashreplace').decode('latin-1')
    return [line for raw in text.split('\n')
            for line in (textwrap.wrap(raw, width, replace_whitespace=False,
                                       drop_whitespace=False) or [''])]


class Report:
    def __init__(self):
        self.doc = fitz.open()
        self.toc = []
        self.manifest = []

    def page(self, title, landscape=False):
        page = self.doc.new_page(width=842 if landscape else 595,
                                 height=595 if landscape else 842)
        page.insert_text((32, 35), title, fontsize=17, color=BLUE)
        page.draw_line((32, 47), (page.rect.width - 32, 47), color=BLUE)
        return page

    def text(self, title, body, level=1, mono=False):
        first = len(self.doc) + 1
        lines = wrapped(body, 100 if mono else 90)
        for start in range(0, max(1, len(lines)), 51):
            page = self.page(title if start == 0 else title + ' (continued)')
            y = 70
            for line in lines[start:start + 51]:
                page.insert_text((32, y), line, fontsize=8.5 if mono else 10,
                                 fontname='cour' if mono else 'helv', color=GRAY)
                y += 14
        self.toc.append([level, title, first])

    def plot(self, item, section, level=2):
        path = item['path']
        with fitz.open(path) as original:
            if original.needs_pass:
                raise ValueError('Password-protected plot')
            if not original.is_pdf:
                pdf_bytes = original.convert_to_pdf()
                source = fitz.open('pdf', pdf_bytes)
            else:
                source = original
            try:
                if not len(source):
                    raise ValueError('Empty plot document')
                first = len(self.doc) + 1
                for n in range(len(source)):
                    page = self.page(f"{section} | {item['title']}", landscape=True)
                    page.insert_text((32, 63), item['stage'], fontsize=10, color=GRAY)
                    page.show_pdf_page(fitz.Rect(32, 76, 810, 524), source, n)
                    y = 535
                    for line in wrapped(str(path), 165):
                        page.insert_text((32, y + 5), line, fontsize=7, color=GRAY)
                        y += 9
                self.toc.append([level, item['title'] + ': ' + path.stem, first])
                self.manifest.append({**item, 'path': str(path), 'first_page': first,
                                      'pages': len(source)})
            finally:
                if source is not original:
                    source.close()

    def save(self, output, chip):
        total = len(self.doc)
        for i, page in enumerate(self.doc):
            page.insert_text((32, page.rect.height - 17),
                             f'{chip} | Page {i + 1} / {total}', fontsize=8, color=GRAY)
        self.doc.set_toc(self.toc)
        self.doc.set_metadata({'title': f'{chip} - APTS scan report',
                               'creator': 'make_scan_report.py'})
        self.doc.embfile_add('plot_manifest.json',
                             json.dumps(self.manifest, indent=2).encode())
        output.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replacement avoids destroying an existing report on failure.
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.pdf', delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            self.doc.save(temporary, garbage=4, deflate=True)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('chip_dir', type=Path, help='Input acquisition directory for one chip')
    parser.add_argument('--output_directory', '--analysis-dir', '-odir', type=Path,
                        help='Analysis output root containing results/ (default: chip_dir)')
    parser.add_argument('--output', '-o', type=Path, help='Report PDF (default: output root/results/scan_report.pdf)')
    parser.add_argument('--config', type=Path, nargs='+', default=[],
                        help='Additional original YAML configurations to print in full')
    parser.add_argument('--vbb', type=float, nargs='+', help='Include only these VBB values')
    args = parser.parse_args(argv)
    chip_dir = args.chip_dir.expanduser().resolve()
    out_root = (args.output_directory or chip_dir).expanduser().resolve()
    results_dir = out_root / 'results'
    output = (args.output or results_dir / 'scan_report.pdf').expanduser().resolve()
    if not chip_dir.is_dir():
        parser.error(f'Input directory does not exist: {chip_dir}')
    if output.suffix.lower() != '.pdf':
        parser.error('--output must have a .pdf extension')
    items = discover(chip_dir, results_dir, output)
    if args.vbb:
        items = [x for x in items if x['vbb'] is None or
                 any(math.isclose(x['vbb'], v, abs_tol=1e-6) for v in args.vbb)]
    if not items:
        parser.error('No PDF/PNG/JPEG plots found for the requested scan.')

    configs = set()
    for path in chip_dir.rglob('*'):
        if path.suffix.lower() in {'.json', '.yaml', '.yml'} and path.is_file():
            if 'results' not in path.relative_to(chip_dir).parts:
                configs.add(path.resolve())
    # Decoded run sidecars provide metadata when acquisition JSON is unavailable.
    if not any(p.suffix.lower() == '.json' for p in configs):
        configs.update(results_dir.glob('source/*.json'))
    for path in args.config:
        path = path.expanduser().resolve()
        if not path.is_file():
            parser.error(f'Configuration file does not exist: {path}')
        if path.suffix.lower() not in {'.yaml', '.yml'}:
            parser.error('--config accepts YAML files only (.yaml or .yml)')
        configs.add(path)
    configs = sorted(configs, key=lambda p: (len(p.parts), str(p)))
    metadata = []
    for path in configs:
        if path.suffix.lower() == '.json':
            value = read_json(path)
            if isinstance(value, dict):
                metadata.append(value)
    # JSON sidecars supply cover metadata only; do not print or attach them.
    configs = [path for path in configs if path.suffix.lower() in {'.yaml', '.yml'}]
    chips = sorted({str(d['chip_ID']) for d in metadata if d.get('chip_ID')})
    if len(chips) > 1:
        parser.error(f'Multiple chips found in metadata: {chips}. Use one chip directory per report.')
    chip = chips[0] if chips else chip_dir.name
    groups = defaultdict(list)
    for item in items:
        groups[item['vbb']].append(item)
    vbbs = sorted(v for v in groups if v is not None)
    report = Report()
    body = [f'Chip: {chip}', f'Generated: {datetime.now(timezone.utc).isoformat(timespec="seconds")}',
            f'Acquisition directory: {chip_dir}', f'Analysis results: {results_dir}',
            f'Plots selected: {len(items)}', f'Configuration files: {len(configs)}', '',
            'Sections (also available as PDF bookmarks):']
    body += [f'VBB = {v:g} V: {len(groups[v])} plot files' for v in vbbs]
    if None in groups:
        body.append(f'Cross-VBB / unassigned plots: {len(groups[None])}')
    for key in ['proximity', 'ireset', 'temp', 'git_commit', 'git_dirty']:
        values = sorted({str(d[key]) for d in metadata if key in d})
        if values:
            body.append(f'{key}: {", ".join(values)}')
    body += ['', 'Configuration dumps follow before the plot sections. Original files are also attached.',
             'Each VBB section retains all run timestamps, IRESET settings and temperatures; see source paths.',
             'PDF/PNG duplicates with the same stem are included once, preferring PDF.',
             'Cross-VBB or unassigned plots are kept in a separate section; no bias is guessed.',
             'Seed: largest signal in a central pixel. Matrix: 3x3 sum including subthreshold pixels.',
             'Recorded plots and metadata are not recalculated.']
    if args.vbb:
        body.append('VBB filter applies to plots; configuration dumps remain complete.')
    if not configs:
        body.append('No saved configuration found. Supply --config to include the original scan settings.')
    report.text('APTS scan report', '\n'.join(body))
    if configs:
        report.text('Scan configuration and metadata',
                    'Complete saved YAML configuration files.\n\n' +
                    '\n'.join(str(p) for p in configs))
    for i, path in enumerate(configs, 1):
        raw = path.read_bytes()
        content = raw.decode('utf-8')
        report.text(f'Configuration {i}: {path.suffix.lstrip(".").upper()}',
                    str(path) + '\n\n' + content, level=2, mono=True)
        report.doc.embfile_add(f'{i:03d}_{path.name}', raw)
    failures = []
    for vbb in vbbs + ([None] if None in groups else []):
        title = f'VBB = {vbb:g} V' if vbb is not None else 'Cross-VBB / unassigned plots'
        counts = Counter(item['stage'] for item in groups[vbb])
        overview = [f'{len(groups[vbb])} plot files', '']
        overview += [f'{stage}: {count}' for stage, count in counts.items()]
        if vbb is not None:
            missing = [s for s in ['Acquisition QA', 'Gain calibration',
                                   'Source data quality', 'Source analysis'] if s not in counts]
            if missing:
                overview += ['', 'No plots found for: ' + ', '.join(missing),
                             'Only existing outputs are included; this report does not rerun missing steps.']
        report.text(title, '\n'.join(overview))
        for item in groups[vbb]:
            before = len(report.doc)
            try:
                report.plot(item, title)
            except Exception as exc:
                if len(report.doc) > before:
                    report.doc.delete_pages(before, len(report.doc) - 1)
                message = f'{item["path"]}: {exc}'
                failures.append(message)
                print('WARNING: ' + message, file=sys.stderr)
    if not report.manifest:
        parser.error('None of the discovered plots could be read; no report written.')
    if failures:
        report.text('Plots that could not be included', '\n\n'.join(failures))
    report.save(output, chip)
    print(f'Report: {output}\n{len(report.doc)} pages, {len(report.manifest)} plot files, '
          f'{len(vbbs)} VBB sections, {len(failures)} failed plots.')
    report.doc.close()
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
