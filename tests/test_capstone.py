import base64
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from src.core.config import ROOT, SUITES
from src.evaluation import check_evidence as checker
from src.retrieval import page_retrieval as reader


def test_runtime_manifest_preserves_questions_without_reference_answers():
    shared = json.loads((ROOT / 'data/questions.json').read_bytes())
    suite = json.loads((ROOT / 'data/suites' / SUITES['capstone']).read_bytes())
    assert suite['expected_total_pages'] == 450
    assert suite['questions'] == [
        {'id': q['id'], 'question': q['question']} for q in shared
    ]
    assert len(suite['documents']) == 7
    for doc in suite['documents']:
        pointer = subprocess.check_output([
            'git', 'show', f"HEAD:data/pdfs/{Path(doc['file']).name}",
        ], cwd=ROOT, text=True)
        assert f"oid sha256:{doc['sha256']}" in pointer
    assert not any(key in json.dumps(suite) for key in (
        'expected_answer', 'expected_page_ids', 'category',
    ))


def test_top_five_ranking_keeps_legacy_top_three_default():
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE VIRTUAL TABLE pages USING fts5('
                   'source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer)')
        db.executemany('INSERT INTO pages VALUES (?, ?, ?, ?, ?)', [
            ('report', i, 'text', 'revenue 2024', 'Issuer') for i in range(1, 8)
        ])
        assert len(reader.rank(db, 'revenue')) == 3
        assert [p['page'] for p in reader.rank(db, 'revenue', top_k=5)] == [1, 2, 3, 4, 5]


def test_forced_modes_share_the_first_three_ranked_pages_without_mutating_them():
    pages = [{'source': 'report', 'page': i, 'route': 'image' if i == 1 else 'text'}
             for i in range(1, 6)]
    original = [p.copy() for p in pages]
    previous = {'source': 'report', 'page': 99, 'route': 'text'}
    for mode in ('text', 'image'):
        selected = reader.evidence_for('What does the pie chart show?', pages, True,
                                       previous, answer_mode=mode)
        assert [p['page'] for p in selected] == [1, 2, 3]
        assert all(p['route'] == mode for p in selected)
    assert pages == original


def test_image_page_set_preserves_image_order_and_metadata_citations(tmp_path, monkeypatch):
    import pymupdf

    path = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), 'First page')
        pdf.new_page().insert_text((30, 30), 'Second page')
        pdf.save(path)
    pages = [{'source': 'report', 'page': p, 'body': 'OCR SHOULD NOT ENTER IMAGE PROMPT'}
             for p in (2, 1)]
    captured = []

    def respond(payload):
        captured.append(payload)
        return {'message': {'content': json.dumps({
            'answer': 'A supported answer', 'evidence_ids': ['E2', 'E1'],
        })}}

    monkeypatch.setattr(reader, 'post_chat', respond)
    result = reader.ask_image_pages('Read both pages', pages, {'report': path})
    message = captured[0]['messages'][0]
    assert len(message['images']) == 2
    assert 'OCR SHOULD NOT' not in message['content']
    assert 'E1' in message['content'] and 'E2' in message['content']
    assert result['image_dpi'] == 160 and result['evidence_kind'] == 'full_page'
    for i, encoded in enumerate(message['images'], 1):
        assert result['evidence_sha256'][f'E{i}'] == hashlib.sha256(
            base64.b64decode(encoded)
        ).hexdigest()
    assert result['citations'] == [
        {'source': 'report', 'page': 1}, {'source': 'report', 'page': 2},
    ]


def test_corpus_total_rejects_wrong_page_count_before_answers():
    stats = [{'source': 'one', 'pages': {'text': 2, 'image': 1, 'blank': 1}}]
    reader.validate_page_total({'expected_total_pages': 4}, stats)
    with pytest.raises(ValueError, match='page count'):
        reader.validate_page_total({'expected_total_pages': 450}, stats)


@pytest.mark.parametrize('drift', ['missing_candidates', 'wrong_candidates_type', 'retrieve_only'])
def test_capstone_evidence_checker_handles_suite_without_legacy_path(tmp_path, monkeypatch, drift):
    suite = {'documents': [{'id': 'report', 'file': 'report.pdf', 'sha256': 'pdf-hash'}],
             'questions': [{'id': 'Q01', 'question': 'Revenue?'}], 'expected_total_pages': 450}
    manifest_bytes = json.dumps(suite).encode()
    runner_bytes = b'approved runner'
    seen = []

    def approved(commit, paths):
        seen.append(paths)
        return manifest_bytes if paths[0].startswith('data/suites/') else runner_bytes

    monkeypatch.setattr(checker, 'approved_file', approved)
    monkeypatch.setitem(SUITES, 'capstone', 'capstone.json')
    rows = [
        {'type': 'index', 'documents': [{'source': 'report', 'pages': {'text': 450}}],
         'top_k': 5, 'answer_mode': 'text', 'retrieve_only': False},
        {'type': 'query', 'case_id': 'Q01', 'status': 'NOT_COVERED',
         'top_k': 5, 'answer_mode': 'text',
         'candidates': [{'source': 'report', 'page': 1}],
         'raw_response': {'message': {'content': 'original refusal'}}},
    ]
    raw = ('\n'.join(json.dumps(row) for row in rows) + '\n').encode()
    (tmp_path / 'responses.jsonl').write_bytes(raw)
    (tmp_path / 'runner.log').write_text('completed')
    info = {
        'commit': 'a' * 40, 'suite': 'capstone', 'case_ids': ['Q01'],
        'retrieve_only': False, 'multiple_pages': True, 'top_k': 5, 'answer_mode': 'text',
        'exit_code': 0, 'started_utc': 'start', 'finished_utc': 'finish',
        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'runner_sha256': hashlib.sha256(runner_bytes).hexdigest(),
        'input_sha256': {'report.pdf': 'pdf-hash',
                         'tessdata/eng.traineddata': checker.OCR_SHA256},
        'responses_sha256': hashlib.sha256(raw).hexdigest(),
    }
    (tmp_path / 'run.json').write_text(json.dumps(info))
    checker.check_evidence(tmp_path, 'a' * 40, 'capstone', multiple_pages=True,
                           top_k=5, answer_mode='text')
    assert seen[0] == ('data/suites/capstone.json',)
    with pytest.raises(ValueError, match='answer_mode'):
        checker.check_evidence(tmp_path, 'a' * 40, 'capstone', multiple_pages=True,
                               top_k=5, answer_mode='image')

    def save_rows():
        raw = ('\n'.join(json.dumps(row) for row in rows) + '\n').encode()
        (tmp_path / 'responses.jsonl').write_bytes(raw)
        info['responses_sha256'] = hashlib.sha256(raw).hexdigest()
        (tmp_path / 'run.json').write_text(json.dumps(info))

    if drift == 'retrieve_only':
        rows[0]['retrieve_only'] = True
    elif drift == 'missing_candidates':
        rows[1].pop('candidates')
    else:
        rows[1]['candidates'] = 'not a list'
    save_rows()
    with pytest.raises(ValueError, match='retrieve_only' if drift == 'retrieve_only' else 'candidates'):
        checker.check_evidence(tmp_path, 'a' * 40, 'capstone', multiple_pages=True,
                               top_k=5, answer_mode='text')
    rows[0]['retrieve_only'] = False
    rows[1]['candidates'] = [{'source': 'report', 'page': 1}]
    # A model refusal is evidence too; losing its raw reply must fail review.
    rows[1]['candidates'] = [{'source': 'report', 'page': 1}]
    rows[1].pop('raw_response')
    save_rows()
    with pytest.raises(ValueError, match='raw model response'):
        checker.check_evidence(tmp_path, 'a' * 40, 'capstone', multiple_pages=True,
                               top_k=5, answer_mode='text')
    rows[1]['candidates'] = []
    save_rows()
    checker.check_evidence(tmp_path, 'a' * 40, 'capstone', multiple_pages=True,
                           top_k=5, answer_mode='text')


def test_capstone_requires_top_five_and_multiple_pages(monkeypatch, capsys):
    from src.evaluation import benchmark
    import sys

    monkeypatch.setattr(sys, 'argv', ['runner', '--commit', 'a' * 40,
                                     '--suite', 'capstone', '--input-dir', 'data/capstone'])
    monkeypatch.setattr(benchmark, 'git', lambda *args: 'a' * 40 if args[0] == 'rev-parse' else '')
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    assert 'requires --top-k 5 --multiple-pages' in capsys.readouterr().err


@pytest.mark.parametrize('mode', ['text', 'image'])
def test_main_runs_explicit_comparator_and_preserves_refusal(tmp_path, monkeypatch, mode):
    import pymupdf
    import sys

    source = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), ('Revenue increased in 2024. ' * 12))
        pdf.save(source)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps({
        'expected_total_pages': 1,
        'documents': [{'id': 'report', 'file': 'report.pdf', 'issuer': 'Issuer',
                       'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}],
        'questions': [{'id': 'Q01', 'question': 'Revenue in 2024?'}],
    }))
    calls = []

    def respond(payload):
        calls.append(payload)
        return {'message': {'content': '{"answer":"NOT_COVERED","evidence_ids":[]}'}}

    monkeypatch.setattr(reader, 'post_chat', respond)
    output = tmp_path / 'responses.jsonl'
    monkeypatch.setattr(sys, 'argv', ['reader', '--manifest', str(manifest), '--input-dir',
                                     str(tmp_path), '--output', str(output), '--top-k', '5',
                                     '--multiple-pages', '--answer-mode', mode])
    reader.main()
    index, query = [json.loads(line) for line in output.read_text().splitlines()]
    assert index['retrieve_only'] is False and index['answer_mode'] == mode
    assert query['status'] == 'NOT_COVERED' and query['raw_response']
    assert query['selected_evidence'] == [
        {'id': 'E1', 'source': 'report', 'page': 1, 'route': mode},
    ]
    assert ('images' in calls[0]['messages'][0]) is (mode == 'image')


def test_blocked_model_stops_before_next_question(tmp_path, monkeypatch):
    import sys

    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps({'documents': [], 'questions': [
        {'id': 'Q01', 'question': 'First question'},
        {'id': 'Q02', 'question': 'Second question'},
    ]}))
    monkeypatch.setattr(reader, 'index_pdfs', lambda *args: [])
    monkeypatch.setattr(reader, 'rank', lambda *args: [
        {'source': 'report', 'page': 1, 'route': 'text', 'body': 'Source text'},
    ])
    calls = []

    def unavailable(payload):
        calls.append(payload)
        raise OSError('Ollama unavailable')

    monkeypatch.setattr(reader, 'post_chat', unavailable)
    output = tmp_path / 'responses.jsonl'
    monkeypatch.setattr(sys, 'argv', ['reader', '--manifest', str(manifest), '--input-dir',
                                     str(tmp_path), '--output', str(output),
                                     '--answer-mode', 'text'])
    with pytest.raises(SystemExit) as error:
        reader.main()
    assert error.value.code == 1
    assert len(calls) == 1
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2 and rows[1]['status'] == 'blocked'
