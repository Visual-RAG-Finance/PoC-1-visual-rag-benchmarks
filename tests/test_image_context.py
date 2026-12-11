import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation import benchmark
from src.evaluation import check_evidence as checker
from src.retrieval import page_retrieval as reader


def test_larger_image_context_preserves_the_same_images_and_prompt(tmp_path, monkeypatch):
    import pymupdf

    source = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        for label in ('First', 'Second', 'Third'):
            pdf.new_page().insert_text((30, 30), label)
        pdf.save(source)
    pages = [{'source': 'report', 'page': i} for i in range(1, 4)]
    requests = []

    def respond(payload):
        requests.append(payload)
        if payload['options']['num_ctx'] < 9052:
            raise OSError('request (9052 tokens) exceeds context (8192 tokens)')
        return {'message': {'content': '{"answer":"Supported","evidence_ids":["E1"]}'}}

    monkeypatch.setattr(reader, 'post_chat', respond)
    old = reader.ask_image_pages('Read the pages', pages, {'report': source})
    updated = reader.ask_image_pages('Read the pages', pages, {'report': source}, num_ctx=16384)
    assert old['status'] == 'blocked' and updated['status'] == 'answered'
    assert requests[0]['messages'] == requests[1]['messages']
    assert requests[0]['options'] == {'temperature': 0, 'num_ctx': 8192}
    assert requests[1]['options'] == {'temperature': 0, 'num_ctx': 16384}
    assert old['evidence_sha256'] == updated['evidence_sha256']
    assert updated['image_dpi'] == old['image_dpi'] == 160
    assert updated['request_options'] == requests[1]['options']
    assert updated['raw_response']


def test_benchmark_forwards_and_records_image_context(tmp_path, monkeypatch):
    manifest = {'documents': [], 'questions': [{'id': 'Q01', 'question': 'Read the pages'}]}
    (tmp_path / 'capstone.json').write_text(json.dumps(manifest))
    ocr = tmp_path / 'inputs/tessdata/eng.traineddata'
    ocr.parent.mkdir(parents=True)
    ocr.write_bytes(b'ocr fixture')
    monkeypatch.setattr(benchmark, 'SUITES_DIR', tmp_path)
    monkeypatch.setattr(benchmark, 'RESULTS_DIR', tmp_path / 'results')
    monkeypatch.setattr(benchmark, 'OCR_SHA256', hashlib.sha256(ocr.read_bytes()).hexdigest())
    monkeypatch.setattr(benchmark, 'git', lambda *args: 'a' * 40 if args[0] == 'rev-parse' else '')
    calls = []
    original_run = benchmark.subprocess.run

    def run(command, **kwargs):
        if not isinstance(command, list) or '--manifest' not in command:
            return original_run(command, **kwargs)
        calls.append(command)
        output = Path(command[command.index('--output') + 1])
        output.write_text('{"fixture":"runner output"}\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', [
        'runner', '--commit', 'a' * 40, '--suite', 'capstone',
        '--input-dir', str(tmp_path / 'inputs'),
        '--top-k', '5', '--multiple-pages', '--answer-mode', 'image', '--image-num-ctx', '16384',
    ])
    assert benchmark.main() == 0
    command = calls[0]
    assert command[command.index('--image-num-ctx') + 1] == '16384'
    info = json.loads(next((tmp_path / 'results').glob('*/run.json')).read_bytes())
    assert info['image_num_ctx'] == 16384 and info['answer_mode'] == 'image'


def test_reader_cli_sends_and_records_the_requested_image_context(tmp_path, monkeypatch):
    import pymupdf

    source = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        for i in range(3):
            pdf.new_page().insert_text((30, 30), f'Revenue 2024 page {i + 1}')
        pdf.save(source)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps({
        'expected_total_pages': 3,
        'documents': [{'id': 'report', 'file': 'report.pdf', 'issuer': 'Issuer',
                       'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}],
        'questions': [{'id': 'Q01', 'question': 'Revenue 2024?'}],
    }))
    requests = []

    def respond(payload):
        requests.append(payload)
        return {'message': {'content': '{"answer":"Supported","evidence_ids":["E1"]}'}}

    monkeypatch.setattr(reader, 'post_chat', respond)
    output = tmp_path / 'responses.jsonl'
    monkeypatch.setattr(sys, 'argv', [
        'reader', '--manifest', str(manifest), '--input-dir', str(tmp_path),
        '--output', str(output), '--top-k', '5', '--multiple-pages',
        '--answer-mode', 'image', '--image-num-ctx', '16384',
    ])
    reader.main()
    index, query = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(requests[0]['messages'][0]['images']) == 3
    assert requests[0]['options']['num_ctx'] == 16384
    assert index['image_num_ctx'] == query['image_num_ctx'] == 16384
    assert query['request_options']['num_ctx'] == 16384
    assert query['status'] == 'answered'


@pytest.mark.parametrize('module', [benchmark, reader])
@pytest.mark.parametrize('value', ['0', '-1'])
def test_context_must_be_positive(module, value, tmp_path, monkeypatch, capsys):
    args = ['runner', '--image-num-ctx', value, '--answer-mode', 'image']
    if module is benchmark:
        args += ['--commit', 'a' * 40, '--suite', 'capstone', '--input-dir', str(tmp_path)]
    else:
        args += ['--output', str(tmp_path / 'responses.jsonl')]
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert 'positive' in capsys.readouterr().err


@pytest.mark.parametrize('module', [benchmark, reader])
def test_custom_image_context_rejected_for_text_mode(module, tmp_path, monkeypatch, capsys):
    args = ['runner', '--image-num-ctx', '16384', '--answer-mode', 'text']
    if module is benchmark:
        args += ['--commit', 'a' * 40, '--suite', 'capstone', '--input-dir', str(tmp_path)]
    else:
        args += ['--output', str(tmp_path / 'responses.jsonl')]
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert 'image answer mode' in capsys.readouterr().err


@pytest.fixture
def image_evidence(tmp_path, monkeypatch):
    manifest = {'documents': [{'id': 'report', 'file': 'report.pdf', 'sha256': 'pdf-hash'}],
                'questions': [{'id': 'Q01', 'question': 'Read'}], 'expected_total_pages': 450}
    manifest_bytes = json.dumps(manifest).encode()
    runner_bytes = b'approved runner'
    monkeypatch.setattr(checker, 'approved_file', lambda commit, paths:
                        manifest_bytes if paths[0].startswith('data/suites/') else runner_bytes)
    rows = [
        {'type': 'index', 'documents': [{'source': 'report', 'pages': {'text': 450}}],
         'top_k': 5, 'answer_mode': 'image', 'retrieve_only': False, 'image_num_ctx': 16384},
        {'type': 'query', 'case_id': 'Q01', 'status': 'answered', 'top_k': 5,
         'answer_mode': 'image', 'image_num_ctx': 16384,
         'candidates': [{'source': 'report', 'page': 1}],
         'request_options': {'temperature': 0, 'num_ctx': 16384},
         'raw_response': {'message': {'content': 'original answer'}}},
    ]
    info = {
        'commit': 'a' * 40, 'suite': 'capstone', 'case_ids': ['Q01'],
        'retrieve_only': False, 'multiple_pages': True, 'top_k': 5, 'answer_mode': 'image',
        'image_num_ctx': 16384, 'exit_code': 0, 'started_utc': 'start', 'finished_utc': 'finish',
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'runner_sha256': hashlib.sha256(runner_bytes).hexdigest(),
        'input_sha256': {'report.pdf': 'pdf-hash',
                         'tessdata/eng.traineddata': checker.OCR_SHA256},
    }

    def save():
        raw = ('\n'.join(json.dumps(row) for row in rows) + '\n').encode()
        (tmp_path / 'responses.jsonl').write_bytes(raw)
        info['responses_sha256'] = hashlib.sha256(raw).hexdigest()
        (tmp_path / 'run.json').write_text(json.dumps(info))
        (tmp_path / 'runner.log').write_text('completed')

    save()
    return tmp_path, info, rows, save


@pytest.mark.parametrize('field', ['metadata', 'index', 'query', 'request'])
def test_checker_validates_agreed_context_at_every_record(image_evidence, field):
    folder, info, rows, save = image_evidence
    checker.check_evidence(folder, 'a' * 40, 'capstone', multiple_pages=True,
                           top_k=5, answer_mode='image', image_num_ctx=16384)
    if field == 'metadata':
        info['image_num_ctx'] = 8192
    elif field == 'index':
        rows[0]['image_num_ctx'] = 8192
    elif field == 'query':
        rows[1]['image_num_ctx'] = 8192
    else:
        rows[1]['request_options']['num_ctx'] = 8192
    save()
    with pytest.raises(ValueError, match='context|image_num_ctx'):
        checker.check_evidence(folder, 'a' * 40, 'capstone', multiple_pages=True,
                               top_k=5, answer_mode='image', image_num_ctx=16384)


def test_original_text_and_retrieval_evidence_remain_checkable():
    base = Path(__file__).resolve().parents[1] / 'evidence'
    commit = '3d344a4a4db9c6c8dfed7b0d4720029fa2f10245'
    checker.check_evidence(base / '20261211T064516Z-capstone-xa8iupkh', commit, 'capstone',
                           multiple_pages=True, top_k=5, answer_mode='text')
    checker.check_evidence(base / '20261211T063128Z-capstone-b9sp9eiy', commit, 'capstone',
                           multiple_pages=True, top_k=5, retrieve_only=True)
