"""Tests for grounded decision memo generation, Gemini structured JSON, and numeric-consistency audit."""

from __future__ import annotations

import json
from types import SimpleNamespace

from upliftiq.data.loaders import generate_synthetic_uplift_data
from upliftiq.llm.memo import generate_deterministic_memo
from upliftiq.llm.verifier import verify_memo_consistency
from upliftiq.schemas import CitedMetric, StructuredDecisionMemo
from upliftiq.service import run_full_analysis


def test_grounded_memo_passes_numeric_consistency_audit() -> None:
    ds = generate_synthetic_uplift_data(n_rows=6000, seed=7)
    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=300,
        include_causal_forest=False,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    assert res.consistency_audit.passed is True
    assert res.consistency_audit.total_numbers_checked > 5
    assert len(res.consistency_audit.mismatched_claims) == 0


def test_verifier_catches_hallucinated_numbers() -> None:
    stats_table = {
        "n_total": 10000.0,
        "relative_lift_pct": 12.34,
        "cuped_variance_reduction_pct": 41.2,
        "policy_gain_vs_propensity_pct": 35.5,
        "budget_fraction_pct": 20.0,
    }
    hallucinated_memo = StructuredDecisionMemo(
        decision="SHIP",
        confidence="HIGH",
        headline="SHIP at 20% budget with +99.9% lift",
        executive_summary="Across 10,000 users, lift was +12.34% and variance dropped 41.2%.",
        experiment_validity_assessment="No SRM detected across 10,000 users.",
        uplift_and_targeting_recommendation="Targeting top 20% improves conversions by +88.0% over propensity.",
        cited_metrics=[CitedMetric(name="relative_lift_pct", value=12.34, unit="%")],
        key_risks=["Cost could rise by $777."],
        next_actions=["Roll out to 20%."],
        provider_used="mock-llm",
    )

    audit = verify_memo_consistency(hallucinated_memo, stats_table)
    assert audit.passed is False
    bad_values = {round(m.parsed_value, 2) for m in audit.mismatched_claims}
    assert {99.9, 88.0, 777.0} <= bad_values


def test_gemini_structured_json_retry_and_header_auth(monkeypatch) -> None:
    ds = generate_synthetic_uplift_data(n_rows=3000, seed=11)
    baseline_res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=200,
        include_causal_forest=False,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    grounded_payload = baseline_res.memo.model_dump(exclude={"provider_used", "provider_note"})
    bad_payload = dict(grounded_payload)
    bad_payload["headline"] = "SHIP immediately with +999.5% hallucinated lift"

    calls: list[dict] = []

    def fake_post(url: str, headers: dict | None = None, json: dict | None = None, timeout: float = 30.0):
        calls.append({"url": url, "headers": headers or {}, "body": json or {}})
        payload = bad_payload if len(calls) == 1 else grounded_payload
        resp_data = {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(payload)}]}}]}
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: resp_data,
        )

    monkeypatch.setattr("upliftiq.llm.memo.httpx.post", fake_post)

    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=200,
        include_causal_forest=False,
        llm_provider="gemini",
        llm_api_key="test-gemini-key-secret",
        llm_model="gemini-2.5-flash",
        log_to_mlflow=False,
    )

    assert len(calls) == 2
    assert "key=" not in calls[0]["url"]
    assert calls[0]["headers"]["x-goog-api-key"] == "test-gemini-key-secret"
    assert calls[0]["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseSchema" in calls[0]["body"]["generationConfig"]
    assert "previous_audit_failure_fix_these_numbers" in calls[1]["body"]["contents"][0]["parts"][0]["text"]
    assert res.memo.provider_used == "gemini"
    assert "retry" in (res.memo.provider_note or "")
    assert res.consistency_audit.passed is True
