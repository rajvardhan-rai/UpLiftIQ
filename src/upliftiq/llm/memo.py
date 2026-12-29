"""Grounded structured JSON decision-memo generator."""

from __future__ import annotations

import json
import time
import httpx

from upliftiq.config import settings
from upliftiq.llm.verifier import verify_memo_consistency
from upliftiq.schemas import (
    CitedMetric,
    ExperimentAnalysisResult,
    NumericConsistencyReport,
    StructuredDecisionMemo,
    TargetingPolicyComparison,
    UpliftModelMetrics,
)


def _determine_policy_decision(
    experiment: ExperimentAnalysisResult,
    policy: TargetingPolicyComparison,
) -> tuple[str, str]:
    """Deterministic decision rubric grounded in SRM, significance, power, and policy ROI."""
    if experiment.srm.srm_detected:
        return "DO_NOT_SHIP", "HIGH"

    sig_result = experiment.bootstrap_cuped or experiment.bootstrap_raw
    best_strategy = max(
        (s for s in policy.strategies if s.strategy_name.endswith("Policy")),
        key=lambda s: s.net_incremental_value,
    )

    if sig_result.is_statistically_significant and sig_result.estimate > 0 and best_strategy.net_incremental_value > 0:
        return "SHIP", "HIGH"

    if best_strategy.net_incremental_value > 0 and (
        not sig_result.is_statistically_significant
        or (experiment.power_assessment is not None and (experiment.power_assessment.achieved_power or 1.0) < 0.80)
    ):
        return "EXTEND_TEST", "MEDIUM"

    return "DO_NOT_SHIP", "MEDIUM"


def generate_deterministic_memo(
    experiment: ExperimentAnalysisResult,
    uplift_models: list[UpliftModelMetrics],
    policy: TargetingPolicyComparison,
) -> StructuredDecisionMemo:
    """Synthesize a tightly grounded decision memo directly from canonical stats (zero hallucination)."""
    decision, confidence = _determine_policy_decision(experiment, policy)
    best_model = uplift_models[0]
    sig = experiment.bootstrap_cuped or experiment.bootstrap_raw
    cuped = experiment.cuped

    best_policy_strat = next(
        s for s in policy.strategies if s.strategy_name == f"{policy.best_uplift_model} Policy"
    )
    prop_strat = next(
        s for s in policy.strategies if s.strategy_name.startswith("Propensity Targeting")
    )

    if decision == "SHIP":
        headline = (
            f"SHIP {policy.best_uplift_model} at {policy.budget_fraction * 100:.0f}% budget: "
            f"+{policy.headline_gain_vs_propensity_pct:.1f}% incremental conversions over propensity targeting"
        )
    elif decision == "EXTEND_TEST":
        headline = (
            f"EXTEND TEST on {experiment.dataset_name}: promising {policy.best_uplift_model} lift "
            f"({policy.headline_gain_vs_propensity_pct:+.1f}% vs propensity), awaiting stronger ATE power"
        )
    else:
        reason = "SRM detected" if experiment.srm.srm_detected else "insufficient causal lift / negative net value"
        headline = f"DO NOT SHIP {experiment.dataset_name}: {reason}"

    cuped_sentence = ""
    if cuped is not None and experiment.bootstrap_cuped is not None:
        cuped_sentence = (
            f" CUPED variance reduction cut estimator variance by {cuped.variance_reduction_pct:.2f}% "
            f"(SE reduced from {cuped.raw_se:.5f} to {cuped.cuped_se:.5f}), yielding a CUPED ATE of "
            f"{cuped.cuped_ate * 100:+.3f} percentage points (p={cuped.p_value_cuped:.4f})."
        )

    exec_summary = (
        f"Across {experiment.n_total:,} randomized users ({experiment.n_control:,} control, "
        f"{experiment.n_treatment:,} treatment), baseline conversion was {experiment.control_rate * 100:.2f}% "
        f"vs {experiment.treatment_rate * 100:.2f}% in treatment, a raw relative lift of "
        f"{experiment.relative_lift_pct:+.2f}% ({experiment.bootstrap_raw.confidence_level * 100:.0f}% "
        f"bootstrap CI: [{experiment.bootstrap_raw.relative_ci_lower_pct:+.2f}%, "
        f"{experiment.bootstrap_raw.relative_ci_upper_pct:+.2f}%]).{cuped_sentence}"
    )

    power_note = ""
    if experiment.power_assessment is not None and experiment.power_assessment.achieved_power is not None:
        power_note = (
            f" Statistical power for a {experiment.power_assessment.mde_relative * 100:.1f}% relative MDE "
            f"is {experiment.power_assessment.achieved_power * 100:.1f}% "
            f"(required sample size: {experiment.power_assessment.required_total_n:,})."
        )

    srm_status = "FAILED (SRM detected)" if experiment.srm.srm_detected else "PASSED"
    validity = (
        f"Sample-Ratio-Mismatch check {srm_status}: observed treatment allocation was "
        f"{experiment.srm.observed_treatment_ratio * 100:.2f}% vs expected "
        f"{experiment.srm.expected_treatment_ratio * 100:.2f}% (chi2={experiment.srm.chi2_statistic:.2f}, "
        f"p={experiment.srm.p_value:.4f}).{power_note}"
    )

    uplift_rec = (
        f"{best_model.model_name} ranked highest with AUUC={best_model.auuc:.5f} and "
        f"Qini={best_model.qini_coefficient:.5f}. Under a {policy.budget_fraction * 100:.0f}% targeting budget "
        f"({policy.target_user_count:,} evaluation users), {policy.best_uplift_model} delivers "
        f"{best_policy_strat.estimated_incremental_conversions:.1f} incremental conversions "
        f"(${best_policy_strat.estimated_incremental_revenue:,.2f} incremental revenue, "
        f"${best_policy_strat.net_incremental_value:,.2f} net value), compared to "
        f"{prop_strat.estimated_incremental_conversions:.1f} incremental conversions under propensity targeting "
        f"({policy.headline_gain_vs_propensity_pct:+.1f}% gain vs propensity, "
        f"{policy.headline_gain_vs_random_pct:+.1f}% vs random)."
    )

    cited_metrics = [
        CitedMetric(name="n_total", value=float(experiment.n_total), unit=" users"),
        CitedMetric(name="relative_lift_pct", value=round(experiment.relative_lift_pct, 4), unit="%"),
        CitedMetric(name="srm_p_value", value=round(experiment.srm.p_value, 6), unit=""),
        CitedMetric(name="best_qini_coefficient", value=round(best_model.qini_coefficient, 6), unit=""),
        CitedMetric(
            name="policy_gain_vs_propensity_pct",
            value=round(policy.headline_gain_vs_propensity_pct, 2),
            unit="%",
        ),
    ]
    if cuped is not None:
        cited_metrics.append(
            CitedMetric(
                name="cuped_variance_reduction_pct",
                value=round(cuped.variance_reduction_pct, 2),
                unit="%",
            )
        )

    risks = []
    if experiment.srm.srm_detected:
        risks.append(
            f"SRM p-value {experiment.srm.p_value:.4f} is below alpha={experiment.srm.alpha}; randomization may be broken."
        )
    if not sig.is_statistically_significant:
        risks.append(
            f"Bootstrap {sig.confidence_level * 100:.0f}% CI [{sig.relative_ci_lower_pct:+.2f}%, "
            f"{sig.relative_ci_upper_pct:+.2f}%] crosses zero."
        )
    if best_policy_strat.net_incremental_value <= 0:
        risks.append(
            f"Net incremental value is ${best_policy_strat.net_incremental_value:,.2f} at "
            f"${policy.cost_per_target:.2f} cost per targeted user."
        )
    if not risks:
        risks.append(
            f"Ensure treatment effect stability across cohorts before expanding past {policy.budget_fraction * 100:.0f}% budget."
        )

    if decision == "SHIP":
        next_actions = [
            f"Deploy {policy.best_uplift_model} scoring to target the top {policy.budget_fraction * 100:.0f}% highest-uplift users.",
            f"Maintain a holdout slice to monitor ${best_policy_strat.net_incremental_value:,.2f} expected net value in production.",
        ]
    elif decision == "EXTEND_TEST":
        next_actions = [
            f"Continue data collection toward {experiment.power_assessment.required_total_n:,} total users."
            if experiment.power_assessment
            else "Extend test runtime to accumulate additional conversions.",
            f"Pre-register {policy.best_uplift_model} top-{policy.budget_fraction * 100:.0f}% policy for post-test rollout.",
        ]
    else:
        next_actions = [
            "Audit assignment pipeline and logging before running further traffic."
            if experiment.srm.srm_detected
            else "Refine treatment creative or restrict targeting strictly to positive-uplift deciles.",
        ]

    return StructuredDecisionMemo(
        decision=decision,  # type: ignore[arg-type]
        confidence=confidence,  # type: ignore[arg-type]
        headline=headline,
        executive_summary=exec_summary,
        experiment_validity_assessment=validity,
        uplift_and_targeting_recommendation=uplift_rec,
        cited_metrics=cited_metrics,
        key_risks=risks,
        next_actions=next_actions,
        provider_used="deterministic",
    )


def _build_llm_prompt(
    dataset_name: str,
    stats_table: dict[str, float],
    categorical_context: dict[str, str | bool],
    correction_feedback: str | None = None,
) -> tuple[str, str]:
    system_prompt = (
        "You are a Principal Experimentation & Causal Science Copilot. "
        "Write a concise, executive-ready decision memo as STRICT JSON matching the required schema. "
        "CRITICAL GROUNDING RULE: Every single number, percentage, dollar amount, sample size, p-value, "
        "or metric you write in ANY field MUST come verbatim (or standard rounded form) from the provided "
        "`stats_table`. NEVER invent, estimate, or extrapolate new numbers. Do not write step numbers or list indices."
    )
    payload = {
        "dataset_name": dataset_name,
        "categorical_context": categorical_context,
        "stats_table": {k: round(v, 6) for k, v in stats_table.items()},
        "required_json_schema": {
            "decision": "SHIP | DO_NOT_SHIP | EXTEND_TEST",
            "confidence": "HIGH | MEDIUM | LOW",
            "headline": "string",
            "executive_summary": "string",
            "experiment_validity_assessment": "string",
            "uplift_and_targeting_recommendation": "string",
            "cited_metrics": [{"name": "stat_key_from_stats_table", "value": 0.0, "unit": "string"}],
            "key_risks": ["string"],
            "next_actions": ["string"],
        },
    }
    if correction_feedback:
        payload["previous_audit_failure_fix_these_numbers"] = correction_feedback

    return system_prompt, json.dumps(payload, indent=2)


def _call_openai_json(
    system_prompt: str,
    user_prompt: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    from openai import OpenAI

    key = api_key or settings.openai_api_key
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured.")
    client = OpenAI(api_key=key, base_url=settings.openai_base_url)
    resp = client.chat.completions.create(
        model=model or settings.openai_model,
        response_format={"type": "json_object"},
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    return json.loads(content)


_GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "decision": {"type": "STRING", "enum": ["SHIP", "DO_NOT_SHIP", "EXTEND_TEST"]},
        "confidence": {"type": "STRING", "enum": ["HIGH", "MEDIUM", "LOW"]},
        "headline": {"type": "STRING"},
        "executive_summary": {"type": "STRING"},
        "experiment_validity_assessment": {"type": "STRING"},
        "uplift_and_targeting_recommendation": {"type": "STRING"},
        "cited_metrics": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "value": {"type": "NUMBER"},
                    "unit": {"type": "STRING"},
                },
                "required": ["name", "value", "unit"],
            },
        },
        "key_risks": {"type": "ARRAY", "items": {"type": "STRING"}},
        "next_actions": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "decision",
        "confidence",
        "headline",
        "executive_summary",
        "experiment_validity_assessment",
        "uplift_and_targeting_recommendation",
        "cited_metrics",
        "key_risks",
        "next_actions",
    ],
}


def _call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    key = (api_key or settings.gemini_api_key or "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    target_model = (model or settings.gemini_model).strip()
    candidate_models = [target_model]
    if target_model != "gemini-flash-lite-latest":
        candidate_models.append("gemini-flash-lite-latest")

    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": _GEMINI_RESPONSE_SCHEMA,
            "temperature": 0.0,
        },
    }
    last_exc: Exception | None = None
    for cand_model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
        for _net_try in range(2):
            try:
                resp = httpx.post(url, headers=headers, json=body, timeout=35.0)
                if resp.status_code in (429, 503):
                    time.sleep(1.0)
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                time.sleep(0.5)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in (429, 503):
                    continue
                raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gemini request failed.")


def _call_ollama_json(
    system_prompt: str,
    user_prompt: str,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    body = {
        "model": model or settings.ollama_model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = httpx.post(url, json=body, timeout=30.0)
    resp.raise_for_status()
    return json.loads(resp.json()["message"]["content"])


def generate_grounded_decision_memo(
    experiment: ExperimentAnalysisResult,
    uplift_models: list[UpliftModelMetrics],
    policy: TargetingPolicyComparison,
    canonical_stats_table: dict[str, float],
    provider_override: str | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
) -> tuple[StructuredDecisionMemo, NumericConsistencyReport]:
    """Generate a structured JSON decision memo and run the automated numeric-consistency check."""
    provider = (provider_override or settings.upliftiq_llm_provider).lower()

    if provider == "auto":
        if api_key_override:
            provider = "openai" if api_key_override.startswith("sk-") else "gemini"
        elif settings.gemini_api_key:
            provider = "gemini"
        elif settings.openai_api_key:
            provider = "openai"
        else:
            provider = "deterministic"

    if provider == "deterministic":
        memo = generate_deterministic_memo(experiment, uplift_models, policy)
        memo.provider_note = "Generated using zero-key deterministic grounded synthesizer."
        audit = verify_memo_consistency(memo, canonical_stats_table)
        return memo, audit

    decision_hint, conf_hint = _determine_policy_decision(experiment, policy)
    categorical_context = {
        "srm_detected": experiment.srm.srm_detected,
        "is_statistically_significant": (
            experiment.bootstrap_cuped or experiment.bootstrap_raw
        ).is_statistically_significant,
        "best_uplift_model": policy.best_uplift_model,
        "recommended_decision_rubric": decision_hint,
        "recommended_confidence": conf_hint,
    }

    caller = {
        "openai": _call_openai_json,
        "gemini": _call_gemini_json,
        "ollama": _call_ollama_json,
    }.get(provider)

    if caller is None:
        memo = generate_deterministic_memo(experiment, uplift_models, policy)
        memo.provider_note = f"Unknown provider '{provider}'; used deterministic grounded synthesizer."
        audit = verify_memo_consistency(memo, canonical_stats_table)
        return memo, audit

    feedback: str | None = None
    last_memo: StructuredDecisionMemo | None = None
    last_audit: NumericConsistencyReport | None = None
    last_error: str | None = None

    for attempt in range(2):
        try:
            sys_prompt, usr_prompt = _build_llm_prompt(
                experiment.dataset_name, canonical_stats_table, categorical_context, feedback
            )
            raw_json = caller(
                sys_prompt,
                usr_prompt,
                api_key=api_key_override,
                model=model_override,
            )
            raw_json["provider_used"] = provider
            raw_json["provider_note"] = (
                f"Generated with {provider} ({model_override or (settings.gemini_model if provider == 'gemini' else settings.openai_model)})"
                + (" after numeric self-correction retry." if attempt > 0 else ".")
            )
            memo = StructuredDecisionMemo.model_validate(raw_json)
            audit = verify_memo_consistency(memo, canonical_stats_table)
            last_memo, last_audit = memo, audit
            if audit.passed:
                return memo, audit
            feedback = "; ".join(f"{m.raw_token} ({m.context})" for m in audit.mismatched_claims)
        except httpx.HTTPStatusError as exc:
            last_error = f"{provider} HTTP {exc.response.status_code}"
            break
        except Exception as exc:
            last_error = f"{provider} error ({type(exc).__name__}: {exc})"
            break

    # Safe grounded fallback if external LLM fails or fails numeric consistency twice
    if last_memo is not None and last_audit is not None:
        return last_memo, last_audit

    memo = generate_deterministic_memo(experiment, uplift_models, policy)
    memo.provider_note = f"{last_error or 'External LLM unavailable'}; fell back safely to deterministic grounded memo."
    audit = verify_memo_consistency(memo, canonical_stats_table)
    return memo, audit
