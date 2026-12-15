"""CPU-only unit tests for E6 two-stage citation-ID and claim-support verification."""

from __future__ import annotations

import json

import pytest

from src.retrieval import claim_verifier as e6


def _sample_beigene_evidence() -> dict[str, dict]:
    return {
        "E1": {
            "source": "2025032701037",
            "page": 1,
            "route": "text",
            "body": (
                "BeiGene, Ltd. (Stock Code: 06160) Annual Results Announcement for the Year "
                "Ended December 31, 2024. The consolidated results of the Company for the year "
                "ended December 31, 2024 have been prepared under U.S. generally accepted "
                "accounting principles (U.S. GAAP) and reviewed by the Audit Committee."
            ),
        },
        "E2": {
            "source": "2025032701037",
            "page": 71,
            "route": "text",
            "body": (
                "Important Events after the Reporting Period. Publication of Annual Results "
                "and Annual Report on the website of the HKEX and the Company."
            ),
        },
    }


def _sample_apple_evidence() -> dict[str, dict]:
    return {
        "E1": {
            "source": "FY24_Q4_Consolidated_Financial_Statements",
            "page": 4,
            "route": "text",
            "body": (
                "Apple Inc. Reconciliation of Non-GAAP to GAAP Results of Operations "
                "Twelve Months Ended September 28, 2024 (in millions, except per share amounts). "
                "GAAP Net Income $93,736; Non-GAAP Tax Provision Adjustment $10,246; "
                "Non-GAAP Adjusted Net Income $103,982; GAAP Diluted EPS $6.08; "
                "Non-GAAP Adjusted Diluted EPS $6.75."
            ),
        }
    }


def _sample_q21_unrelated_evidence() -> dict[str, dict]:
    return {
        "E1": {
            "source": "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            "page": 5,
            "route": "image",
            "body": (
                "MSC Industrial Direct Highly Fragmented Industrial Distribution Market FY2024 "
                "overview showing customer count and revenue potential across industrial "
                "distributors in North America with over 2.4 million SKUs."
            ),
        },
        "E2": {
            "source": "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            "page": 24,
            "route": "image",
            "body": (
                "MSC Industrial Direct Fiscal 2024 Q4 financial presentation slide discussing "
                "gross margin, operating expenses, working capital efficiency, and branch "
                "network expansion across North America."
            ),
        },
        "E3": {
            "source": "Annual-Audit-Report-2023-2024",
            "page": 13,
            "route": "image",
            "body": (
                "Management and Development Foundation Notes to the Financial Statements for "
                "the year ended 30 June 2024 reporting grant receipts and project costs in Rupees."
            ),
        },
    }


@pytest.mark.parametrize(
    "reply,expected_status",
    [
        ("not json", "invalid_response"),
        ('{"answer": 123, "evidence_ids": ["E1"]}', "invalid_response"),
        ('{"answer": "U.S. GAAP"}', "invalid_citation"),
        ('{"answer": "U.S. GAAP", "evidence_ids": ["E9"]}', "invalid_citation"),
        ('{"answer": "U.S. GAAP", "evidence_ids": []}', "invalid_citation"),
        ('{"answer": "U.S. GAAP", "evidence_ids": ["E1", 5]}', "invalid_citation"),
        ('{"answer": "NOT_COVERED", "evidence_ids": []}', "refusal_exact"),
        ('{"answer": "NOT_COVERED", "evidence_id": ""}', "refusal_exact"),
        ('{"answer": "Not covered", "evidence_ids": []}', "refusal_nonstandard"),
        ('{"answer": "Not available in the provided pages.", "evidence_ids": []}', "refusal_nonstandard"),
        ('{"answer": "NOT_COVERED", "evidence_ids": ["E1"]}', "refusal_nonstandard"),
    ],
)
def test_stage1_handles_invalid_ids_and_refusal_protocols(reply, expected_status):
    evidence = _sample_beigene_evidence()
    result = e6.verify_response(
        "Under which accounting standard were consolidated results prepared?",
        reply,
        evidence,
        use_llm=False,
    )
    assert result["citation_id_validity"]["status"] == expected_status
    assert result["claim_support"]["status"] == "not_applicable"
    assert result["needs_human_review"] is (expected_status == "refusal_nonstandard")


def test_stage1_resolves_metadata_only_and_deduplicates_ids():
    evidence = _sample_beigene_evidence()
    reply = json.dumps(
        {
            "answer": "U.S. GAAP, 06160",
            "evidence_ids": ["E2", "E1", "E2"],
            "page": 999,
            "source": "hallucinated-doc",
        }
    )
    stage1 = e6.check_citation_validity(reply, evidence)
    assert stage1["status"] == "valid"
    assert stage1["cited_evidence_ids"] == ["E2", "E1"]
    assert stage1["citations"] == [
        {
            "evidence_id": "E2",
            "source": "2025032701037",
            "page": 71,
            "page_id": "2025032701037::p71",
            "route": "text",
        },
        {
            "evidence_id": "E1",
            "source": "2025032701037",
            "page": 1,
            "page_id": "2025032701037::p1",
            "route": "text",
        },
    ]


def test_keyword_and_numeric_match_alone_never_proves_claim_support():
    evidence = _sample_beigene_evidence()
    reply = json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]})
    result = e6.verify_response(
        "Under which accounting standard were BeiGene's 2024 results prepared, and what is its stock code?",
        reply,
        evidence,
        use_llm=False,
    )
    assert result["citation_id_validity"]["status"] == "valid"
    assert result["claim_support"]["status"] == "uncertain_needs_review"
    assert result["needs_human_review"] is True
    assert "deterministic_signals_not_proof_llm_required" in result["claim_support"]["review_reasons"]


def test_supported_claim_verified_with_qwen3_4b_at_8192_context(monkeypatch):
    evidence = _sample_beigene_evidence()
    captured: list[dict] = []

    def fake_chat(payload, timeout=300):
        captured.append(payload)
        return {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "E1 explicitly states U.S. GAAP and Stock Code 06160.",
                    }
                )
            }
        }

    monkeypatch.setattr(e6, "post_chat", fake_chat)
    reply = json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]})
    result = e6.verify_response(
        "Under which accounting standard were BeiGene's 2024 results prepared, and what is its stock code?",
        reply,
        evidence,
        use_llm=True,
    )
    assert len(captured) == 1
    assert captured[0]["model"] == "qwen3:4b"
    assert captured[0]["options"] == {"temperature": 0, "num_ctx": 8192}
    assert captured[0]["keep_alive"] == 0
    assert "Evidence ID: E1" in captured[0]["messages"][0]["content"]
    assert "Evidence ID: E2" not in captured[0]["messages"][0]["content"]

    assert result["citation_id_validity"]["status"] == "valid"
    assert result["claim_support"]["status"] == "supported"
    assert result["needs_human_review"] is False


def test_unrelated_valid_ids_pass_stage1_but_fail_stage2_claim_support(monkeypatch):
    evidence = _sample_q21_unrelated_evidence()

    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": [
                            "Tesla automotive revenue $215B",
                            "Tesla vehicle delivery count 145K",
                        ],
                        "reason": "Cited pages are MSC Industrial Direct and MDF, not Tesla.",
                    }
                )
            }
        },
    )
    reply = json.dumps(
        {
            "answer": (
                "Tesla's total automotive revenue in FY2024 was $215B, and the vehicle "
                "delivery count was 145K."
            ),
            "evidence_ids": ["E1", "E2", "E3"],
        }
    )
    result = e6.verify_response(
        "What was Tesla's total automotive revenue and vehicle delivery count in FY2024?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["citation_id_validity"]["status"] == "valid"
    assert [c["evidence_id"] for c in result["citation_id_validity"]["citations"]] == [
        "E1",
        "E2",
        "E3",
    ]
    assert result["claim_support"]["signals"]["signal"] == "likely_unsupported"
    assert result["claim_support"]["status"] == "unsupported"
    assert result["needs_human_review"] is False


def test_unsupported_financial_number_on_matching_entity_page_is_caught(monkeypatch):
    evidence = _sample_apple_evidence()

    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["GAAP Net Income $55,000 million"],
                        "reason": "E1 reports GAAP Net Income of $93,736 million, not $55,000 million.",
                    }
                )
            }
        },
    )
    reply = json.dumps(
        {
            "answer": "Apple's FY2024 GAAP Net Income was $55,000 million.",
            "evidence_ids": ["E1"],
        }
    )
    result = e6.verify_response(
        "What was Apple's FY2024 GAAP Net Income?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["citation_id_validity"]["status"] == "valid"
    assert result["claim_support"]["status"] == "unsupported"
    assert "55000m" in result["claim_support"]["signals"]["unmatched_numbers"]
    assert result["needs_human_review"] is False


def test_llm_and_heuristic_disagreement_flags_human_review(monkeypatch):
    evidence = _sample_q21_unrelated_evidence()

    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "Claims match.",
                    }
                )
            }
        },
    )
    reply = json.dumps(
        {
            "answer": "Tesla's automotive revenue in FY2024 was $215B and deliveries were 145K.",
            "evidence_ids": ["E1"],
        }
    )
    result = e6.verify_response(
        "What was Tesla's total automotive revenue and vehicle delivery count in FY2024?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["claim_support"]["status"] == "uncertain_needs_review"
    assert result["needs_human_review"] is True
    assert "llm_heuristic_disagreement" in result["claim_support"]["review_reasons"]


def test_missing_requested_year_disagreement_flags_human_review(monkeypatch):
    evidence = _sample_apple_evidence()

    # Even if qwen3:4b mistakenly says supported on a 2025 year-trap question,
    # missing requested year 2025 triggers disagreement review.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "Net income appears on E1.",
                    }
                )
            }
        },
    )
    reply = json.dumps(
        {
            "answer": "Apple's FY2025 GAAP Net Income was $93,736 million.",
            "evidence_ids": ["E1"],
        }
    )
    result = e6.verify_response(
        "What was Apple's GAAP Net Income for fiscal year 2025?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["claim_support"]["status"] == "uncertain_needs_review"
    assert result["needs_human_review"] is True
    assert "llm_heuristic_disagreement" in result["claim_support"]["review_reasons"]
    assert result["claim_support"]["signals"]["missing_question_years"] == ["2025"]


def test_derived_calculation_and_llm_uncertain_and_visual_page_flag_human_review(monkeypatch):
    apple_evidence = _sample_apple_evidence()
    # Derived percentage (10.93%) is not verbatim on page -> keep supported but flag human review.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "Inputs 10,246 / 93,736 = 10.93%.",
                    }
                )
            }
        },
    )
    calc_reply = json.dumps(
        {
            "answer": "Apple's adjustment is $10,246 million / $93,736 million = 10.93%.",
            "evidence_ids": ["E1"],
        }
    )
    calc_result = e6.verify_response(
        "Calculate Apple's adjustment as a percentage of GAAP Net Income.",
        calc_reply,
        apple_evidence,
        use_llm=True,
    )
    assert calc_result["claim_support"]["status"] == "supported"
    assert calc_result["needs_human_review"] is True
    assert (
        "unmatched_numbers_check_calculations_or_units"
        in calc_result["claim_support"]["review_reasons"]
    )

    # Explicit 'uncertain' verdict from qwen3:4b flags human review.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "uncertain",
                        "unsupported_claims": [],
                        "reason": "OCR text is ambiguous.",
                    }
                )
            }
        },
    )
    uncertain_result = e6.verify_response("Question?", calc_reply, apple_evidence, use_llm=True)
    assert uncertain_result["claim_support"]["status"] == "uncertain_needs_review"
    assert uncertain_result["needs_human_review"] is True
    assert "llm_verdict_uncertain" in uncertain_result["claim_support"]["review_reasons"]

    # Visual/image page with matching entity where text-only qwen3:4b says unsupported
    # must flag human visual review rather than blindly rejecting chart readings.
    visual_evidence = {
        "E1": {
            "source": "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            "page": 5,
            "route": "image",
            "body": (
                "MSC Industrial Direct Highly Fragmented Industrial Distribution Market "
                "visual pyramid slide describing large and very small customer segments."
            ),
        }
    }
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["1% customer count", "39% revenue potential"],
                        "reason": "Chart labels missing from text layer.",
                    }
                )
            }
        },
    )
    visual_reply = json.dumps(
        {
            "answer": "MSC Large companies represent 1% of Customer Count and 39% of Revenue Potential.",
            "evidence_ids": ["E1"],
        }
    )
    visual_result = e6.verify_response(
        "According to MSC's pyramid chart, what share do Large companies represent?",
        visual_reply,
        visual_evidence,
        use_llm=True,
    )
    assert visual_result["claim_support"]["status"] == "uncertain_needs_review"
    assert visual_result["needs_human_review"] is True
    assert (
        "llm_unsupported_on_visual_page_needs_visual_review"
        in visual_result["claim_support"]["review_reasons"]
    )


def test_llm_transport_and_schema_errors_flag_human_review(monkeypatch):
    evidence = _sample_beigene_evidence()
    reply = json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]})

    def fail_chat(payload, timeout=300):
        raise OSError("Ollama unreachable")

    monkeypatch.setattr(e6, "post_chat", fail_chat)
    err_result = e6.verify_response("Question?", reply, evidence, use_llm=True)
    assert err_result["claim_support"]["status"] == "uncertain_needs_review"
    assert err_result["needs_human_review"] is True
    assert err_result["claim_support"]["llm_assessment"]["status"] == "error"

    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {"message": {"content": '{"verdict":"maybe"}'}},
    )
    bad_schema = e6.verify_response("Question?", reply, evidence, use_llm=True)
    assert bad_schema["claim_support"]["status"] == "uncertain_needs_review"
    assert bad_schema["needs_human_review"] is True
    assert bad_schema["claim_support"]["llm_assessment"]["status"] == "invalid_verifier_response"


def test_verifier_enforces_required_model_and_context():
    evidence = _sample_beigene_evidence()
    reply = json.dumps({"answer": "U.S. GAAP", "evidence_ids": ["E1"]})
    with pytest.raises(ValueError, match="additional models are not permitted"):
        e6.verify_response("Q?", reply, evidence, use_llm=True, model="qwen3:8b")
    with pytest.raises(ValueError, match="8192"):
        e6.verify_response("Q?", reply, evidence, use_llm=True, num_ctx=4096)


@pytest.mark.parametrize(
    "reply",
    [
        '{"answer": "Not covered"}',
        '{"answer": "Not covered", "evidence_ids": []}',
        '{"answer": "Not covered", "evidence_ids": ["E1"]}',
        '{"answer": "Not available in the provided pages.", "evidence_id": "E1"}',
    ],
)
def test_semantic_refusal_is_always_nonstandard_and_never_calls_llm(reply, monkeypatch):
    evidence = _sample_beigene_evidence()
    called = False

    def fail_if_called(payload, timeout=300):
        nonlocal called
        called = True
        raise AssertionError("LLM must not be invoked for semantic refusals")

    monkeypatch.setattr(e6, "post_chat", fail_if_called)
    result = e6.verify_response("Question?", reply, evidence, use_llm=True)
    assert called is False
    assert result["citation_id_validity"]["status"] == "refusal_nonstandard"
    assert result["citation_id_validity"]["citations"] == []
    assert result["claim_support"]["status"] == "not_applicable"
    assert result["needs_human_review"] is True
    assert result["disposition"] == "needs_human_review"


@pytest.mark.parametrize("raw_content", ["[1, 2]", "null", '"supported"'])
def test_non_dict_llm_json_returns_invalid_verifier_response_for_human_review(
    raw_content, monkeypatch
):
    evidence = _sample_beigene_evidence()
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {"message": {"content": raw_content}},
    )
    reply = json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]})
    result = e6.verify_response(
        "Under which accounting standard were BeiGene's results prepared?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["claim_support"]["llm_assessment"]["status"] == "invalid_verifier_response"
    assert result["claim_support"]["llm_assessment"]["verdict"] == "uncertain"
    assert result["claim_support"]["status"] == "uncertain_needs_review"
    assert result["needs_human_review"] is True
    assert result["disposition"] == "needs_human_review"


def test_fiscal_year_detection_handles_fy2024_fy2025_fy2026_and_avoids_non_years():
    text = (
        "Results for FY2024, FY 2025, fiscal year 2025, and forecast FY2026 "
        "with amount 2024,000 and decimal 2025.5 and code 06160."
    )
    found = list(dict.fromkeys(e6.YEAR_RE.findall(text)))
    assert found == ["2024", "2025", "2026"]

    evidence = _sample_apple_evidence()
    signals_2025 = e6.analyze_grounding_signals(
        "What was Apple's revenue in FY2025?",
        "Apple's FY2025 GAAP Net Income was $93,736 million.",
        [evidence["E1"]],
    )
    assert signals_2025["missing_question_years"] == ["2025"]
    assert signals_2025["missing_answer_years"] == ["2025"]

    signals_2026 = e6.analyze_grounding_signals(
        "What will Apple's operating income be in FY2026?",
        "Apple's FY2026 net income will be $103,982 million.",
        [evidence["E1"]],
    )
    assert signals_2026["missing_question_years"] == ["2026"]
    assert signals_2026["missing_answer_years"] == ["2026"]


def test_entity_normalization_handles_sandp_nongaap_and_hyphenated_ampersand_names():
    page = {
        "source": "MSCI 2024 Annual Report",
        "page": 52,
        "route": "text",
        "body": (
            "Five-Year Stock Performance Graph comparing MSCI Inc., S&P 500, and Non-GAAP "
            "adjusted metrics audited by Carr, Riggs & Ingram, LLC and UHY Hassan Naeem & Co. "
            "Ending values on December 31, 2024: MSCI $244, S&P 500 $197."
        ),
    }
    signals = e6.analyze_grounding_signals(
        "Compare MSCI Inc., S&P 500, and Non-GAAP performance.",
        "MSCI Inc. ended at $244 and S&P 500 ended at $197 under Non-GAAP reporting.",
        [page],
    )
    assert "s&p" in signals["matched_entities"]
    assert "non-gaap" in signals["matched_entities"]
    assert "msci" in signals["matched_entities"]
    assert signals["unmatched_entities"] == []


def test_question_entities_retained_when_answer_starts_with_capitalized_common_word():
    evidence = _sample_apple_evidence()
    signals_present = e6.analyze_grounding_signals(
        "What was Apple's FY2024 GAAP Net Income?",
        "Operating results show GAAP Net Income was $93,736 million.",
        [evidence["E1"]],
    )
    assert "apple" in signals_present["question_entities"]
    assert "apple" in signals_present["matched_entities"]
    assert "operating" not in signals_present["answer_entities"]
    assert "operating" not in signals_present["unmatched_entities"]

    signals_absent = e6.analyze_grounding_signals(
        "What was Tesla's FY2024 operating income?",
        "Operating income was $93,736 million.",
        [evidence["E1"]],
    )
    assert "tesla" in signals_absent["question_entities"]
    assert "tesla" in signals_absent["unmatched_entities"]
    assert "tesla" not in signals_absent["matched_entities"]


def test_q21_wrong_entity_with_matching_financial_figures_on_text_and_image_routes(monkeypatch):
    # Real Q21 pattern: $215B and 145K literally appear on MSC p5, while Tesla does not.
    msc_body = (
        "MSC Industrial Direct Highly Fragmented Industrial Distribution Market FY2024 "
        "overview (~$215B addressable market, 145K customer count, 2.4 million SKUs) "
        "across North American manufacturing and maintenance supply segments."
    )
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": [
                            "Tesla automotive revenue $215B",
                            "Tesla vehicle delivery count 145K",
                        ],
                        "reason": "The cited evidence pages do not mention Tesla at all.",
                    }
                )
            }
        },
    )
    question = "What was Tesla's total automotive revenue and vehicle delivery count in FY2024?"
    reply = json.dumps(
        {
            "answer": (
                "Tesla's total automotive revenue in FY2024 was $215B, and the vehicle "
                "delivery count was 145K."
            ),
            "evidence_ids": ["E1"],
        }
    )

    # On text-routed page: definitively rejected as unsupported claim.
    text_res = e6.verify_response(
        question,
        reply,
        {"E1": {"source": "MSC", "page": 5, "route": "text", "body": msc_body}},
        use_llm=True,
    )
    assert text_res["citation_id_validity"]["status"] == "valid"
    assert text_res["claim_support"]["signals"]["matched_numbers"] == ["215b", "145k"]
    assert text_res["claim_support"]["signals"]["unmatched_entities"] == ["tesla"]
    assert text_res["claim_support"]["status"] == "unsupported"
    assert text_res["disposition"] == "rejected_unsupported_claim"

    # On image-routed page: retains conservative human-review policy (never accepted as supported).
    img_res = e6.verify_response(
        question,
        reply,
        {"E1": {"source": "MSC", "page": 5, "route": "image", "body": msc_body}},
        use_llm=True,
    )
    assert img_res["citation_id_validity"]["status"] == "valid"
    assert img_res["claim_support"]["llm_assessment"]["verdict"] == "unsupported"
    assert img_res["claim_support"]["status"] == "uncertain_needs_review"
    assert img_res["needs_human_review"] is True
    assert img_res["disposition"] == "needs_human_review"


def test_sign_mismatch_distinguishes_parenthesized_and_negative_from_positive(monkeypatch):
    # Source has negative (565); answer claims positive 565 -> sign mismatch.
    neg_page = {
        "source": "apple",
        "page": 3,
        "route": "text",
        "body": (
            "Apple Inc. Consolidated Statements of Cash Flows (in millions) for FY2024. "
            "Other non-cash expense adjustment was (565) during the period."
        ),
    }
    sig_pos_vs_neg = e6.analyze_grounding_signals(
        "What was Apple's other adjustment in FY2024?",
        "Apple's adjustment was $565 million.",
        [neg_page],
    )
    assert "565m" in sig_pos_vs_neg["sign_mismatches"]
    assert "565m" not in sig_pos_vs_neg["matched_numbers"]

    # Source has positive 565; answer claims -565 / (565) -> sign mismatch.
    pos_page = {
        "source": "apple",
        "page": 3,
        "route": "text",
        "body": (
            "Apple Inc. Consolidated Statements of Cash Flows (in millions) for FY2024. "
            "Other non-cash income adjustment was 565 during the period."
        ),
    }
    sig_neg_vs_pos = e6.analyze_grounding_signals(
        "What was Apple's other adjustment in FY2024?",
        "Apple's adjustment was -565 million (565).",
        [pos_page],
    )
    assert "-565m" in sig_neg_vs_pos["sign_mismatches"]
    assert "-565" in sig_neg_vs_pos["sign_mismatches"]
    assert sig_neg_vs_pos["matched_numbers"] == []

    # Even if LLM mistakenly says supported on a sign flip, disagreement forces human review.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {"verdict": "supported", "unsupported_claims": [], "reason": "565 present."}
                )
            }
        },
    )
    res = e6.verify_response(
        "What was Apple's other adjustment in FY2024?",
        json.dumps({"answer": "Apple's adjustment was $565 million.", "evidence_ids": ["E1"]}),
        {"E1": neg_page},
        use_llm=True,
    )
    assert res["claim_support"]["status"] == "uncertain_needs_review"
    assert res["needs_human_review"] is True
    assert res["disposition"] == "needs_human_review"
    assert "llm_heuristic_disagreement" in res["claim_support"]["review_reasons"]


def test_scale_mismatch_rejects_billion_vs_million_and_standalone_page_number(monkeypatch):
    # $215B must NOT match $215M.
    million_page = {
        "source": "report",
        "page": 10,
        "route": "text",
        "body": (
            "Acme Corp FY2024 financial summary reporting total quarterly revenue of $215M "
            "across North American commercial operations and distribution centers."
        ),
    }
    sig_scale = e6.analyze_grounding_signals(
        "What was Acme's revenue?",
        "Acme revenue was $215B.",
        [million_page],
    )
    assert "215b" in sig_scale["scale_mismatches"]
    assert "215b" not in sig_scale["matched_numbers"]

    # $215B must NOT match a standalone page number "215".
    page_num_doc = {
        "source": "report",
        "page": 215,
        "route": "text",
        "body": (
            "Acme Corp FY2024 corporate governance overview discussing board committees, "
            "audit policies, and shareholder voting procedures.\n\n"
            "                                215\n"
        ),
    }
    sig_pagenum = e6.analyze_grounding_signals(
        "What was Acme's revenue?",
        "Acme revenue was $215B.",
        [page_num_doc],
    )
    assert "215b" in sig_pagenum["unmatched_numbers"]
    assert "215b" not in sig_pagenum["matched_numbers"]

    # Table-header scale "(in millions)" DOES allow "$93,736 million" to match cell "$93,736".
    apple_sig = e6.analyze_grounding_signals(
        "What was Apple's GAAP Net Income?",
        "Apple's GAAP Net Income was $93,736 million.",
        [_sample_apple_evidence()["E1"]],
    )
    assert "93736m" in apple_sig["matched_numbers"]
    assert apple_sig["scale_mismatches"] == []

    # Scale mismatch disagreement forces human review if LLM says supported.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {"verdict": "supported", "unsupported_claims": [], "reason": "215 matches."}
                )
            }
        },
    )
    res = e6.verify_response(
        "What was Acme's revenue?",
        json.dumps({"answer": "Acme revenue was $215B.", "evidence_ids": ["E1"]}),
        {"E1": million_page},
        use_llm=True,
    )
    assert res["claim_support"]["status"] == "uncertain_needs_review"
    assert res["disposition"] == "needs_human_review"
    assert "llm_heuristic_disagreement" in res["claim_support"]["review_reasons"]


def test_multiple_claims_with_one_unsupported_claim_are_rejected(monkeypatch):
    evidence = _sample_beigene_evidence()
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["stock code 99999 (E1 states 06160)"],
                        "reason": "Accounting standard U.S. GAAP is supported, but stock code 99999 is wrong.",
                    }
                )
            }
        },
    )
    reply = json.dumps({"answer": "U.S. GAAP, stock code 99999", "evidence_ids": ["E1"]})
    result = e6.verify_response(
        "Under which accounting standard were BeiGene's 2024 results prepared, and what is its stock code?",
        reply,
        evidence,
        use_llm=True,
    )
    assert result["citation_id_validity"]["status"] == "valid"
    assert result["claim_support"]["status"] == "unsupported"
    assert result["claim_support"]["llm_assessment"]["unsupported_claims"] == [
        "stock code 99999 (E1 states 06160)"
    ]
    assert result["needs_human_review"] is False
    assert result["disposition"] == "rejected_unsupported_claim"


def test_valid_visual_chart_claim_retains_conservative_image_route_policy(monkeypatch):
    visual_evidence = {
        "E1": {
            "source": "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            "page": 5,
            "route": "image",
            "body": (
                "MSC Industrial Direct Highly Fragmented Industrial Distribution Market "
                "visual pyramid slide describing large and very small customer segments."
            ),
        }
    }
    # Even when qwen3:4b says supported, visual page with chart percentages absent from text
    # must stay conservatively flagged for human visual review.
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "Matches pyramid slide.",
                    }
                )
            }
        },
    )
    reply = json.dumps(
        {
            "answer": "MSC Large companies represent 1% of Customer Count and 39% of Revenue Potential.",
            "evidence_ids": ["E1"],
        }
    )
    result = e6.verify_response(
        "According to MSC's pyramid chart, what share do Large companies represent?",
        reply,
        visual_evidence,
        use_llm=True,
    )
    assert result["citation_id_validity"]["status"] == "valid"
    assert result["claim_support"]["status"] == "uncertain_needs_review"
    assert result["needs_human_review"] is True
    assert result["disposition"] == "needs_human_review"
    assert (
        "visual_or_sparse_text_requires_human_review"
        in result["claim_support"]["review_reasons"]
    )


def test_invalid_citation_ids_with_use_llm_true_never_invoke_ollama(monkeypatch):
    evidence = _sample_beigene_evidence()
    called = False

    def fail_if_called(payload, timeout=300):
        nonlocal called
        called = True
        raise AssertionError("Ollama must not be called when Stage 1 citation validity fails")

    monkeypatch.setattr(e6, "post_chat", fail_if_called)
    # Answer itself is factually true on E1, but citation ID E9 is invalid.
    reply = json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E9"]})
    result = e6.verify_response(
        "Under which accounting standard were BeiGene's 2024 results prepared?",
        reply,
        evidence,
        use_llm=True,
    )
    assert called is False
    assert result["citation_id_validity"]["status"] == "invalid_citation"
    assert result["claim_support"]["status"] == "not_applicable"
    assert result["needs_human_review"] is False
    assert result["disposition"] == "rejected_citation_protocol"


def test_all_five_top_level_disposition_values(monkeypatch):
    evidence = _sample_beigene_evidence()

    # 1. supported
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {"verdict": "supported", "unsupported_claims": [], "reason": "Supported."}
                )
            }
        },
    )
    supported = e6.verify_response(
        "BeiGene accounting standard and stock code?",
        json.dumps({"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]}),
        evidence,
        use_llm=True,
    )
    assert supported["disposition"] == "supported"
    assert supported["needs_human_review"] is False

    # 2. exact_refusal
    refusal = e6.verify_response(
        "Tesla revenue?",
        json.dumps({"answer": "NOT_COVERED", "evidence_ids": []}),
        evidence,
        use_llm=True,
    )
    assert refusal["disposition"] == "exact_refusal"
    assert refusal["needs_human_review"] is False

    # 3. rejected_citation_protocol
    bad_cite = e6.verify_response(
        "El Paso return?",
        json.dumps({"answer": "12.08%", "evidence_ids": []}),
        evidence,
        use_llm=True,
    )
    assert bad_cite["disposition"] == "rejected_citation_protocol"
    assert bad_cite["needs_human_review"] is False

    # 4. rejected_unsupported_claim
    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["IFRS"],
                        "reason": "E1 states U.S. GAAP, not IFRS.",
                    }
                )
            }
        },
    )
    unsupported = e6.verify_response(
        "BeiGene accounting standard?",
        json.dumps({"answer": "IFRS", "evidence_ids": ["E1"]}),
        evidence,
        use_llm=True,
    )
    assert unsupported["disposition"] == "rejected_unsupported_claim"
    assert unsupported["needs_human_review"] is False

    # 5. needs_human_review
    nonstandard = e6.verify_response(
        "MSCI FY2026 forecast?",
        json.dumps({"answer": "Not covered", "evidence_ids": []}),
        evidence,
        use_llm=True,
    )
    assert nonstandard["disposition"] == "needs_human_review"
    assert nonstandard["needs_human_review"] is True


def test_cross_page_scale_header_does_not_leak_across_cited_pages():
    page_e1 = {
        "source": "report",
        "page": 1,
        "route": "text",
        "body": (
            "Acme Corp Consolidated Financial Summary (in millions) for FY2024. "
            "Operating revenue was $420 and operating income was $110 across segments."
        ),
    }
    page_e2 = {
        "source": "report",
        "page": 2,
        "route": "text",
        "body": (
            "Note 215 describes governance policies, board committee charters, and "
            "internal audit review schedules for fiscal year 2024."
        ),
    }

    # 215 on E2 must NOT inherit "(in millions)" from E1.
    leak_signals = e6.analyze_grounding_signals(
        "What was Acme's revenue in FY2024?",
        "Revenue was $215 million.",
        [page_e1, page_e2],
    )
    assert "215m" in leak_signals["unmatched_numbers"]
    assert "215m" not in leak_signals["matched_numbers"]

    # Legitimate figures on E1 ($420 and $110) DO still inherit E1's own "(in millions)" header.
    legit_signals = e6.analyze_grounding_signals(
        "What were Acme's revenue and operating income in FY2024?",
        "Revenue was $420 million and operating income was $110 million.",
        [page_e1, page_e2],
    )
    assert "420m" in legit_signals["matched_numbers"]
    assert "110m" in legit_signals["matched_numbers"]
    assert legit_signals["unmatched_numbers"] == []


def test_unscaled_answer_cannot_match_inline_scaled_source_and_preserves_conservative_conversions(
    monkeypatch,
):
    inline_scaled_page = {
        "source": "apple",
        "page": 4,
        "route": "text",
        "body": (
            "Apple Inc. FY2024 summary reporting GAAP Net Income of $93,736M "
            "and Non-GAAP Adjusted Net Income of $103,982M across operations."
        ),
    }

    # 1. Bare "93,736" must NOT match inline-scaled "$93,736M" -> scale_mismatch.
    bare_sig = e6.analyze_grounding_signals(
        "What was Apple's FY2024 GAAP Net Income?",
        "Apple's GAAP Net Income was 93,736.",
        [inline_scaled_page],
    )
    assert "93736" in bare_sig["scale_mismatches"]
    assert "93736" not in bare_sig["matched_numbers"]

    # 2. "$93,736M" matches "$93,736M" cleanly.
    matched_sig = e6.analyze_grounding_signals(
        "What was Apple's FY2024 GAAP Net Income?",
        "Apple's GAAP Net Income was $93,736M.",
        [inline_scaled_page],
    )
    assert "93736m" in matched_sig["matched_numbers"]
    assert matched_sig["scale_mismatches"] == []

    # 3. Uncertain cross-unit conversion ("$93.736 billion" vs "$93,736M") stays unmatched
    #    conservatively and flags human review even if qwen3:4b says supported.
    conv_sig = e6.analyze_grounding_signals(
        "What was Apple's FY2024 GAAP Net Income?",
        "Apple's GAAP Net Income was $93.736 billion.",
        [inline_scaled_page],
    )
    assert "93.736b" in conv_sig["unmatched_numbers"]
    assert "93.736b" not in conv_sig["matched_numbers"]

    monkeypatch.setattr(
        e6,
        "post_chat",
        lambda payload, timeout=300: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "$93,736M equals $93.736 billion.",
                    }
                )
            }
        },
    )
    conv_res = e6.verify_response(
        "What was Apple's FY2024 GAAP Net Income?",
        json.dumps({"answer": "Apple's GAAP Net Income was $93.736 billion.", "evidence_ids": ["E1"]}),
        {"E1": inline_scaled_page},
        use_llm=True,
    )
    assert conv_res["needs_human_review"] is True
    assert conv_res["disposition"] == "needs_human_review"

    # Heuristics alone still never produce a supported verdict even on "$93,736M" vs "$93,736M".
    no_llm_res = e6.verify_response(
        "What was Apple's FY2024 GAAP Net Income?",
        json.dumps({"answer": "Apple's GAAP Net Income was $93,736M.", "evidence_ids": ["E1"]}),
        {"E1": inline_scaled_page},
        use_llm=False,
    )
    assert no_llm_res["claim_support"]["status"] == "uncertain_needs_review"
    assert no_llm_res["disposition"] == "needs_human_review"


@pytest.mark.parametrize(
    "stage1_status,stage2_status,needs_review,expected_disposition",
    [
        ("invalid_citation", "not_applicable", True, "rejected_citation_protocol"),
        ("invalid_response", "not_applicable", True, "rejected_citation_protocol"),
        ("refusal_exact", "not_applicable", True, "exact_refusal"),
        ("refusal_nonstandard", "not_applicable", True, "needs_human_review"),
        ("valid", "supported", True, "needs_human_review"),
        ("valid", "unsupported", False, "rejected_unsupported_claim"),
        ("valid", "supported", False, "supported"),
    ],
)
def test_compute_disposition_hardened_precedence_on_synthetic_inputs(
    stage1_status, stage2_status, needs_review, expected_disposition
):
    disposition = e6.compute_disposition(
        {"status": stage1_status},
        {"status": stage2_status, "needs_human_review": needs_review},
    )
    assert disposition == expected_disposition
