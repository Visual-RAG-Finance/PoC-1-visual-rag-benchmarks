import csv
import importlib
import json
import sys

import pytest


def module():
    return importlib.import_module('src.evaluation.capstone_score')


def sample():
    questions = [
        {'id': 'Q01', 'category': 'prose', 'expected_page_ids': ['a::p2', 'a::p4']},
        {'id': 'Q02', 'category': 'table', 'expected_page_ids': ['b::p3']},
        {'id': 'Q03', 'category': 'out_of_scope', 'expected_page_ids': []},
    ]
    records = [
        {'case_id': 'Q01', 'candidates': [
            {'source': 'a', 'page': 9}, {'source': 'a', 'page': 2},
        ]},
        {'case_id': 'Q02', 'candidates': [{'source': 'wrong', 'page': 3}]},
        {'case_id': 'Q03', 'candidates': []},
    ]
    return questions, records


def test_retrieval_metrics_distinguish_any_hit_from_page_recall_and_full_coverage():
    questions, records = sample()
    result = module().retrieval_metrics(questions, records)
    assert result['answerable_count'] == 2
    assert result['hit_at_1'] == 0
    assert result['hit_at_5'] == 0.5
    assert result['page_recall_at_5'] == 0.25
    assert result['mrr_at_5'] == 0.25
    assert result['complete_target_set_at_5'] == 0
    assert result['categories']['prose']['page_recall_at_5'] == 0.5


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'extra'])
def test_metrics_reject_missing_duplicate_or_extra_questions(change):
    questions, records = sample()
    if change == 'missing':
        records.pop()
    elif change == 'duplicate':
        records.append(records[0])
    else:
        records.append({'case_id': 'unexpected', 'candidates': []})
    with pytest.raises(ValueError, match='case IDs'):
        module().retrieval_metrics(questions, records)


def test_duplicate_candidates_do_not_inflate_recall():
    questions, records = sample()
    records[0]['candidates'] *= 2
    assert module().retrieval_metrics(questions, records)['page_recall_at_5'] == 0.25


def test_cli_outputs_blank_human_scores_even_when_runner_says_answered(tmp_path, monkeypatch):
    score = module()
    questions, records = sample()
    reference = tmp_path / 'questions.json'
    reference.write_text(json.dumps(questions))
    response = tmp_path / 'responses.jsonl'
    rows = [{'type': 'index', 'top_k': 5, 'answer_mode': 'text',
             'retrieve_only': False, 'documents': []}]
    rows += [{'type': 'query', 'status': 'answered', 'answer': 'possibly wrong', **r}
             for r in records]
    response.write_text('\n'.join(json.dumps(row) for row in rows))
    destination = tmp_path / 'review'
    monkeypatch.setattr(sys, 'argv', ['score', '--responses', str(response),
                                     '--questions', str(reference),
                                     '--output-dir', str(destination)])
    assert score.main() == 0
    summary = json.loads((destination / 'retrieval-metrics.json').read_bytes())
    assert summary['qa_scoring'] == 'pending_human_review'
    ledger = list(csv.DictReader((destination / 'qa-review.csv').open()))
    assert len(ledger) == 3
    assert all(row['strict_pass'] == '' and row['partial'] == '' for row in ledger)
    assert not any('expected_answer' in row for row in ledger)
    # A reviewer editing this ledger must not lose work on a repeated command.
    assert score.main() == 1


def test_retrieval_only_cli_does_not_create_a_qa_ledger(tmp_path, monkeypatch):
    score = module()
    questions, records = sample()
    reference = tmp_path / 'questions.json'
    reference.write_text(json.dumps(questions))
    response = tmp_path / 'responses.jsonl'
    rows = [{'type': 'index', 'top_k': 5, 'answer_mode': 'auto',
             'retrieve_only': True, 'documents': []}]
    rows += [{'type': 'query', 'status': 'retrieved', **r} for r in records]
    response.write_text('\n'.join(json.dumps(row) for row in rows))
    destination = tmp_path / 'review'
    monkeypatch.setattr(sys, 'argv', ['score', '--responses', str(response),
                                     '--questions', str(reference),
                                     '--output-dir', str(destination),
                                     '--retrieve-only'])
    assert score.main() == 0
    assert not (destination / 'qa-review.csv').exists()
    assert json.loads((destination / 'retrieval-metrics.json').read_bytes())[
        'qa_scoring'] == 'not_applicable_retrieval_only'
