"""Hand-built writer-shaped fixtures; no private results or model execution."""
import json
import re
import runpy
import sys

import pytest


PRED = 'synthetic prediction sentinel'
TRUTH = 'synthetic truth sentinel'


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def page(name='p-033.jpg', total=2., cold=False, **extra):
    return dict(page=name, cold=cold, total_s=total, layout_s=.5, read_s=.75,
                clean_s=.25, n_text=4, n_captions=2, tiers={'flat': 1, 'lama': 1},
                footprint_gb=2., peak_footprint_gb=3., mps_allocated_gb=.25,
                mps_driver_gb=.5, **extra)


def populate(root, omit=None):
    if omit != 'Layout':
        target = root / 'layout-retest/summary.json'
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({'results': {'torch-mps-compiled': dict(
            load=1., compile=2., first=3., warm=.4, p95=.6, peak1=4., peak20=5.,
            regions=20, pages_same=19, unmatched=1, iou_med=.99, iou_p5=.9,
            iou_min=.8, score_max=.01)}, 'private_path': str(root)}))
    if omit != 'Readers':
        write_jsonl(root / 'read/read-hayai.jsonl', [dict(id='c031', set='f-bj1',
            kind='caption', style='stylized', pred=PRED, error=None, exact=False, cer=.25),
            dict(load_s=3., ms_per_crop_batched=4., ms_per_crop_single=5., peak_gb=6.)])
        # An archival file must never be parsed or counted.
        (root / 'read/read-hayai.orig.jsonl').write_text('not JSON')
    if omit != 'Cleanup':
        write_jsonl(root / 'inpaint/inpaint.jsonl', [dict(id='c031', tier='lama',
            window_px=[512, 512], mask_px=100, ms=25., error=None), dict(peak_gb=2.)])
    if omit != 'Chain':
        write_jsonl(root / 'chain-idle/chain-torch-mps-compiled-idle.jsonl', [
            dict(sample='start', gb=0., pids=[123]),
            page(cold=True, total=10.),
            dict(sample='load:layout', load_s=1., gb=2.),
            page(), dict(sample='idle', gb=0., pids=[])])
        write_jsonl(root / 'chain-idle/chain-torch-mps-compiled-idle-llm.jsonl', [
            dict(i=0, start_s=0., latency_s=2., status=200, prompt_tokens=10,
                 completion_tokens=5, error=None)])


def sections(output):
    parts = re.split(r'^## (.+)\n', output, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def table_rows(output):
    return [[cell.strip() for cell in line.strip('|').split('|')]
            for line in output.splitlines() if line.startswith('|') and not line.startswith('| ---')]


def test_four_sections_and_all_writer_fields(tmp_path, no_process_starts):
    from vbench.report import render
    populate(tmp_path)
    output = render(tmp_path)
    assert list(sections(output)) == ['Layout', 'Readers', 'Cleanup', 'Chain']
    assert 'not run' not in output
    layout = table_rows(sections(output)['Layout'])
    assert layout[1] == ['torch-mps-compiled', '1.000', '2.000', '3.000', '0.400',
                         '0.600', '4.000', '5.000', '20', '19', '1', '0.990',
                         '0.900', '0.800', '0.010']
    assert all(unit in sections(output)['Layout'] for unit in ['(s)', '(GiB)'])
    readers = table_rows(sections(output)['Readers'])
    assert readers[1] == ['f-bj1', '1', '0.000', '0.250', '0', '1',
                          '4.000', '5.000', '3.000', '6.000']
    assert 'run-wide' in sections(output)['Readers']
    assert table_rows(sections(output)['Cleanup'])[1] == [
        '1', '0', '0', '1', '0', '0', '25.000', '2.000']


@pytest.mark.parametrize('missing', ['Layout', 'Readers', 'Cleanup', 'Chain'])
def test_missing_input_does_not_hide_other_sections(tmp_path, missing):
    from vbench.report import render
    populate(tmp_path, omit=missing)
    if missing == 'Readers':
        archive = tmp_path / 'read/read-hayai.orig.jsonl'
        archive.parent.mkdir()
        archive.write_text('not JSON')
    result = sections(render(tmp_path))
    assert result[missing].strip() == 'not run'
    assert all('not run' not in text for name, text in result.items() if name != missing)


def test_empty_folder_and_empty_inputs(tmp_path):
    from vbench.report import render
    assert all(body.strip() == 'not run' for body in sections(render(tmp_path)).values())
    write_jsonl(tmp_path / 'read/read-hayai.jsonl', [])
    write_jsonl(tmp_path / 'inpaint/inpaint.jsonl', [])
    write_jsonl(tmp_path / 'chain-empty/chain-coreml-gpu-fp32-idle.jsonl', [])
    assert all(body.strip() == 'not run' for body in sections(render(tmp_path)).values())


def test_chain_statistics_loads_memory_and_llm(tmp_path):
    from vbench.report import render
    target = tmp_path / 'chain-translating/chain-coreml-gpu-fp32-translating.jsonl'
    rows = [dict(sample='start', gb=99., pids=[10]), page(total=20., cold=True)]
    rows[1].update(layout_s=50., read_s=60., clean_s=70.)
    for stage, seconds in [('layout', 1.), ('reader', 2.), ('lama', 3.)]:
        rows.append(dict(sample='load:' + stage, load_s=seconds, gb=seconds + 1))
    for index, seconds in enumerate([1., 2., 3., 4., 10.]):
        row = page(f'p-{index + 34:03}.jpg', seconds)
        row.update(footprint_gb=3. + index, mps_allocated_gb=.5 + index,
                   mps_driver_gb=1. + index)
        rows.append(row)
    rows.append(page(total=30., cold=True))
    rows[-1].update(footprint_gb=None, mps_allocated_gb=None, mps_driver_gb=None)
    rows[-1].update(layout_s=80., read_s=90., clean_s=100.)
    rows.append(dict(sample='idle', gb=0., pids=[]))
    write_jsonl(target, rows)
    write_jsonl(target.with_name(target.stem + '-llm.jsonl'), [
        dict(i=i, start_s=i, latency_s=latency, status=status, error=error,
             prompt_tokens=None, completion_tokens=None)
        for i, (latency, status, error) in enumerate([
            (1., 200, None), (2., 503, None), (6., 'error', TRUTH)])])
    output = sections(render(tmp_path))['Chain']
    tables = table_rows(output)
    assert ['20.000, 30.000', '5', '4.000', '3.000', '7.600', '10.000'] in tables
    assert ['0.500', '0.750', '0.250'] in tables
    assert ['p-037.jpg', '4.000', '2'] in tables
    assert ['p-038.jpg', '10.000', '2'] in tables
    assert not any(row[0] == 'p-036.jpg' for row in tables)
    assert ['layout', '1', '1.000', '2.000'] in tables
    assert ['reader', '1', '2.000', '3.000'] in tables
    assert ['lama', '1', '3.000', '4.000'] in tables
    assert ['footprint_gb', '7.000', '2.000', '—'] in tables
    assert ['mps_allocated_gb', '4.500', '0.250', '—'] in tables
    assert ['mps_driver_gb', '5.000', '0.500', '—'] in tables
    assert ['3', '1', '3.000', '2.000', '1.000', '6.000'] in tables


def test_reader_sets_side_by_side_f_first_and_errors_separate(tmp_path):
    from vbench.report import render
    for reader, exact, cer in [('hayai', True, 0.), ('mocr-ar', False, .5)]:
        write_jsonl(tmp_path / f'read/read-{reader}.jsonl', [
            dict(id='j1', set='jmb-stylized', pred=PRED, error=None, exact=exact, cer=cer),
            dict(id='f1', set='f-bj1', pred=PRED, error=None, exact=exact, cer=cer),
            dict(id='f2', set='f-bj1', pred='', error='RuntimeError', exact=False, cer=1.),
            dict(load_s=1., ms_per_crop_batched=None, ms_per_crop_single=2., peak_gb=3.)])
    body = sections(render(tmp_path))['Readers']
    rows = table_rows(body)
    assert body.index('hayai') < body.index('mocr-ar')
    assert rows[1] == ['f-bj1', '2', '0.500', '0.500', '1', '0', '—', '2.000', '1.000', '3.000',
                      '2', '0.000', '0.750', '1', '1', '—', '2.000', '1.000', '3.000']
    assert rows[2][0] == 'jmb-stylized'


def test_set_dir_recomputes_normalized_scores_and_falls_back_for_unmatched_ids(tmp_path):
    from vbench.report import render
    write_jsonl(tmp_path / 'sets/crops.jsonl', [dict(id='c031', set='f-bj1', kind='caption',
        style='stylized', truth='Ａー', page='p-033.jpg', box=[0, 0, 4, 4], image='crops/c031.png'),
        dict(id='c033', set='jmb-stylized', kind='caption', style='stylized', truth='アイ',
             page=None, box=None, image='crops/c033.png')])
    write_jsonl(tmp_path / 'read/read-hayai.jsonl', [
        dict(id='c031', set='f-bj1', pred='A -', error=None, exact=False, cer=1.),
        dict(id='c032', set='f-bj1', pred=PRED, error=None, exact=False, cer=.5),
        dict(id='c033', set='jmb-stylized', pred='アウ', error=None, exact=True, cer=0.)])
    rows = table_rows(sections(render(tmp_path, tmp_path / 'sets'))['Readers'])
    assert rows[1] == ['f-bj1', '2', '0.500', '0.250', '0', '1', '—', '—', '—', '—']
    assert rows[2] == ['jmb-stylized', '1', '0.000', '0.500', '0', '1', '—', '—', '—', '—']
    # Optional missing manifest does not suppress already-scored reader rows.
    assert 'not run' not in sections(render(tmp_path, tmp_path / 'missing'))['Readers']


def test_cleanup_counts_skips_and_errors(tmp_path):
    from vbench.report import render
    write_jsonl(tmp_path / 'inpaint/inpaint.jsonl', [
        dict(id='c1', tier='flat', window_px=[8, 8], mask_px=4, ms=10., error=None),
        dict(id='c2', tier='gradient', window_px=[8, 8], mask_px=4, ms=20., error=None),
        dict(id='c3', tier='lama', window_px=[8, 8], mask_px=4, ms=30., error='RuntimeError'),
        dict(id='c4', tier='none', window_px=[0, 0], mask_px=0, ms=0., error=None)])
    assert table_rows(sections(render(tmp_path))['Cleanup'])[1] == [
        '4', '1', '1', '1', '1', '1', '15.000', '—']


def test_multiple_chain_runs_no_warm_pages_and_missing_llm(tmp_path):
    from vbench.report import render
    for folder in ['chain-a', 'chain-b']:
        write_jsonl(tmp_path / folder / 'chain-coreml-gpu-fp32-idle.jsonl', [page(cold=True)])
    output = sections(render(tmp_path))['Chain']
    assert 'chain-a' in output and 'chain-b' in output
    assert table_rows(output).count(['2.000', '0', '—', '—', '—', '—']) == 2
    assert output.count('LLM: not run') == 2


def test_privacy_no_paths_prediction_truth_or_unvalidated_labels(tmp_path):
    from vbench.report import render
    populate(tmp_path)
    unsafe = '/' + 'home' + '/synthetic-private/' + TRUTH
    target = tmp_path / 'chain-idle/chain-torch-mps-compiled-idle.jsonl'
    write_jsonl(target, [page(unsafe, 4.), dict(sample='load:' + unsafe, gb=2., load_s=1.)])
    write_jsonl(tmp_path / 'read/read-extra.jsonl', [
        dict(id='c1', set=unsafe, pred=PRED, truth=TRUTH, error=unsafe, exact=False, cer=1.)])
    write_jsonl(tmp_path / 'sets/crops.jsonl', [dict(id='c031', set='f-bj1', kind='caption',
        style='stylized', truth=TRUTH, page='p-033.jpg', box=None, image='crops/c031.png')])
    output = render(tmp_path, tmp_path / 'sets')
    assert not re.search(r'/(Users|private|home|volume)', output)
    assert PRED not in output and TRUTH not in output
    assert 'p-033.jpg' not in output  # Unsafe page label is not converted from text into a name.


def test_cli_prints_rendered_markdown_without_subprocess(tmp_path, monkeypatch, capsys, no_process_starts):
    populate(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['vbench.report', str(tmp_path), '--set-dir', str(tmp_path / 'missing')])
    monkeypatch.delitem(sys.modules, 'vbench.report', raising=False)
    runpy.run_module('vbench.report', run_name='__main__')
    output = capsys.readouterr()
    assert list(sections(output.out)) == ['Layout', 'Readers', 'Cleanup', 'Chain']
    assert output.err == ''
