"""Render numeric benchmark summaries without exposing reading text or paths."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from . import metrics, sets


def _jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fmt(value):
    return f'{value:.3f}' if _numeric(value) else '—'


def _count(value):
    return str(value) if type(value) is int and value >= 0 else '—'


def _id(value):
    # Labels are IDs, never arbitrary strings from result rows or filenames.
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) else 'unknown'


def _values(rows, key):
    return [row[key] for row in rows if _numeric(row.get(key))]


def _mean(rows, key):
    values = _values(rows, key)
    return mean(values) if values else None


def _table(headers, rows):
    return '\n'.join('| ' + ' | '.join(row) + ' |'
                     for row in [headers, ['---'] * len(headers), *rows])


def _layout(root):
    path = root / 'layout-retest/summary.json'
    if not path.is_file():
        return 'not run'
    results = json.loads(path.read_text()).get('results', {})
    if not results:
        return 'not run'
    keys = ['load', 'compile', 'first', 'warm', 'p95', 'peak1', 'peak20', 'regions',
            'pages_same', 'unmatched', 'iou_med', 'iou_p5', 'iou_min', 'score_max']
    headers = ['Route', 'Load (s)', 'Compile (s)', 'First (s)', 'Warm (s)', 'p95 (s)',
               'Peak1 (GiB)', 'Peak20 (GiB)', 'Regions', 'Pages same', 'Unmatched',
               'IoU median', 'IoU p5', 'IoU min', 'Score max']
    rows = [[_id(route)] + [(_count if key in {'regions', 'pages_same', 'unmatched'} else _fmt)(row.get(key))
                            for key in keys] for route, row in sorted(results.items())]
    return _table(headers, rows)


def _readers(root, set_dir):
    truths = {}
    if set_dir is not None and (set_dir / 'crops.jsonl').is_file():
        truths = {crop.id: crop.truth for crop in sets.load(set_dir)}
    readers = {}
    for path in sorted((root / 'read').glob('read-*.jsonl')):
        if path.name.endswith('.orig.jsonl'):
            continue
        rows = _jsonl(path)
        crops = [row for row in rows if 'id' in row]
        if not crops:
            continue
        # The writer's exact/CER fields already use metrics. Recompute only
        # where the optional manifest supplies the corresponding truth.
        for row in crops:
            if row['id'] in truths:
                row['exact'] = metrics.exact(row['pred'], truths[row['id']])
                row['cer'] = metrics.cer(row['pred'], truths[row['id']])
        summary = next((row for row in reversed(rows) if 'id' not in row), {})
        readers[path.stem.removeprefix('read-')] = (crops, summary)
    if not readers:
        return 'not run'
    names = sorted(readers, key=lambda name: (name not in ('hayai', 'mocr-ar'), name))
    set_names = {row['set'] for crops, _ in readers.values() for row in crops}
    ordered_sets = sorted(set_names, key=lambda name: (not (name == 'f' or name.startswith('f-')), name))
    fields = ['Crops', 'Exact share', 'Mean CER', 'Errors', 'Wrong', 'Batched (ms/crop)',
              'Single (ms/crop)', 'Load (s)', 'Peak (GiB)']
    headers = ['Set'] + [f'{_id(name)} {field}' for name in names for field in fields]
    output = []
    for set_name in ordered_sets:
        cells = [_id(set_name)]
        for name in names:
            crops, summary = readers[name]
            group = [row for row in crops if row['set'] == set_name]
            if not group:
                cells.extend(['—'] * len(fields))
                continue
            cells.extend([str(len(group)), _fmt(sum(row.get('exact') is True for row in group) / len(group)),
                          _fmt(_mean(group, 'cer')), str(sum(bool(row.get('error')) for row in group)),
                          str(sum(not row.get('error') and row.get('exact') is False for row in group))])
            cells.extend(_fmt(summary.get(key)) for key in
                         ['ms_per_crop_batched', 'ms_per_crop_single', 'load_s', 'peak_gb'])
        output.append(cells)
    return ('Timing and memory are run-wide, repeated per set; errors remain in accuracy denominators.\n\n'
            + _table(headers, output))


def _cleanup(root):
    rows = _jsonl(root / 'inpaint/inpaint.jsonl')
    captions = [row for row in rows if 'id' in row]
    if not captions:
        return 'not run'
    tiers = Counter(row.get('tier') for row in captions)
    summary = next((row for row in reversed(rows) if 'id' not in row), {})
    headers = ['Captions', 'Flat', 'Gradient', 'LaMa', 'None', 'Errors', 'Mean (ms/caption)', 'Peak (GiB)']
    cells = [str(len(captions)), *[str(tiers[key]) for key in ['flat', 'gradient', 'lama', 'none']],
             str(sum(bool(row.get('error')) for row in captions)), _fmt(_mean(captions, 'ms')),
             _fmt(summary.get('peak_gb'))]
    return 'All caption rows, including skipped and failed rows.\n\n' + _table(headers, [cells])


def _p90(values):
    """Linear percentile, index (n-1)*0.9; one value gives that value."""
    values = sorted(values)
    index = (len(values) - 1) * .9
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def _chain(root):
    runs = []
    for path in sorted(root.glob('chain*/chain-*.jsonl')):
        if path.name.endswith(('-llm.jsonl', '.orig.jsonl')):
            continue
        route, separator, load = path.stem.removeprefix('chain-').rpartition('-')
        if not separator or load not in {'idle', 'translating'}:
            continue
        rows = _jsonl(path)
        pages = [row for row in rows if 'page' in row]
        if not pages:
            continue
        cold = [row for row in pages if row.get('cold') is True]
        warm = [row for row in pages if row.get('cold') is False]
        times = _values(warm, 'total_s')
        run = [f'Run: {_id(path.parent.name)}; route: {_id(route)}; load: {load}.',
               _table(['Cold total_s (s)', 'Warm n', 'Warm mean (s)', 'Warm median (s)',
                       'Warm p90 (s)', 'Warm max (s)'], [[
                   ', '.join(_fmt(row.get('total_s')) for row in cold) or '—', str(len(warm)),
                   _fmt(mean(times) if times else None), _fmt(median(times) if times else None),
                   _fmt(_p90(times) if times else None), _fmt(max(times) if times else None)]]),
               'Warm p90 uses linear interpolation at (n−1) × 0.9.',
               _table(['Warm layout mean (s)', 'Warm read mean (s)', 'Warm clean mean (s)'],
                      [[_fmt(_mean(warm, key)) for key in ['layout_s', 'read_s', 'clean_s']]])]
        slow = [[_id(row['page']), _fmt(row['total_s']), _count(row.get('n_captions'))]
                for row in warm if _numeric(row.get('total_s')) and row['total_s'] > 3]
        run.append('Warm pages over 3 s:\n\n' + (_table(['Page', 'Seconds', 'Captions'], slow) if slow else 'none'))
        loads = [row for row in rows if str(row.get('sample', '')).startswith('load:')]
        stages = sorted({row['sample'][5:] for row in loads})
        stage_rows = []
        for stage in stages:
            group = [row for row in loads if row['sample'] == 'load:' + stage]
            stage_rows.append([_id(stage), str(len(group)),
                               ', '.join(_fmt(row.get('load_s')) for row in group),
                               ', '.join(_fmt(row.get('gb')) for row in group)])
        run.append('Loads per stage:\n\n' + (_table(['Stage', 'Loads', 'Load times (s)', 'Footprints (GiB)'],
                                                    stage_rows) if stage_rows else 'not run'))
        memory = []
        for key in ['footprint_gb', 'mps_allocated_gb', 'mps_driver_gb']:
            values = _values(pages, key)
            memory.append([key, _fmt(max(values) if values else None),
                           _fmt(pages[0].get(key)), _fmt(pages[-1].get(key))])
        run.append('Memory across all page rows in file order; unknown endpoints remain unknown.\n\n'
                   + _table(['Field (GiB)', 'Peak', 'First', 'Last'], memory))
        llm = _jsonl(path.with_name(path.stem + '-llm.jsonl'))
        if llm:
            latencies = _values(llm, 'latency_s')
            ok = sum(type(row.get('status')) is int and 200 <= row['status'] < 300
                     and not row.get('error') for row in llm)
            run.append('LLM (latencies include failed requests):\n\n' + _table(
                ['Requests', 'OK', 'Latency mean (s)', 'Latency median (s)', 'Latency min (s)', 'Latency max (s)'],
                [[str(len(llm)), str(ok), _fmt(mean(latencies) if latencies else None),
                  _fmt(median(latencies) if latencies else None), _fmt(min(latencies) if latencies else None),
                  _fmt(max(latencies) if latencies else None)]]))
        else:
            run.append('LLM: not run')
        runs.append('\n\n'.join(run))
    return '\n\n'.join(runs) if runs else 'not run'


def render(results_dir: Path, set_dir: Path | None = None) -> str:
    """Read only named benchmark inputs; emit four sections of numeric summaries."""
    root = Path(results_dir)
    set_dir = Path(set_dir) if set_dir is not None else None
    sections = [('Layout', _layout(root)), ('Readers', _readers(root, set_dir)),
                ('Cleanup', _cleanup(root)), ('Chain', _chain(root))]
    return '\n\n'.join(f'## {name}\n\n{body}' for name, body in sections) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', type=Path)
    parser.add_argument('--set-dir', type=Path)
    args = parser.parse_args()
    print(render(args.results_dir, args.set_dir), end='')


if __name__ == '__main__':
    main()
