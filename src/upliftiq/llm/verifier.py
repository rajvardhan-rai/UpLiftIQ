"""Automated numeric-consistency audit for LLM-generated decision memos."""

from __future__ import annotations

import math
import re

from upliftiq.schemas import (
    MatchedClaim,
    MismatchedClaim,
    NumericConsistencyReport,
    StructuredDecisionMemo,
)

# Matches integers, decimals, comma-separated numbers, optional +/-, optional $, optional %, optional scientific notation
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?%?| [+-]?\$?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)"
)

# Better single clean regex without stray space
_CLEAN_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_\.])((?:[+-]?\$?|\$?[+-]?)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?)"
)


def _decimal_places(token: str) -> int:
    clean = token.rstrip("%")
    if "e" in clean.lower():
        return 6
    if "." in clean:
        return len(clean.split(".", 1)[1])
    return 0


def _parse_numeric_token(token: str) -> float | None:
    cleaned = token.strip().replace("$", "").replace(",", "").rstrip("%")
    try:
        val = float(cleaned)
        if math.isfinite(val):
            return val
    except ValueError:
        return None
    return None


def _matches_stat(
    parsed_val: float,
    raw_token: str,
    stats_table: dict[str, float],
) -> tuple[str, float] | None:
    """Check whether `parsed_val` matches any canonical stat within rounding precision."""
    decimals = _decimal_places(raw_token)
    is_pct = raw_token.endswith("%")

    # Rounding half-width for decimal display (e.g. 12.3% could come from 12.34% -> diff <= 0.055)
    rounding_tol = 0.55 * (10.0 ** (-decimals)) if decimals > 0 else 0.55
    candidates = [parsed_val]
    if is_pct:
        # Also allow matching a proportion stat (e.g. 5.0% matching 0.05) or vice-versa
        candidates.append(parsed_val / 100.0)

    best_match: tuple[float, str, float] | None = None

    for key, stat_val in stats_table.items():
        if not math.isfinite(stat_val):
            continue
        for cand in candidates:
            # Strict tolerance: allow rounding tolerance on decimal representation or 0.1% relative for large integers
            tol = max(rounding_tol, abs(stat_val) * 0.001, 1e-6)
            # For exact integers with no decimals and no commas? Still use tight tolerance:
            if decimals == 0 and abs(stat_val) >= 100:
                tol = max(0.55, abs(stat_val) * 0.0005)
            elif decimals > 0:
                tol = max(rounding_tol, abs(stat_val) * 0.002, 1e-6)

            diff = abs(cand - stat_val)
            if diff <= tol:
                # Also guard against sign flips unless stat_val is ~0
                if abs(stat_val) > 1e-5 and (cand * stat_val < 0):
                    continue
                score = diff / max(abs(stat_val), 1.0)
                if best_match is None or score < best_match[0]:
                    best_match = (score, key, stat_val)

    if best_match is None:
        return None
    return best_match[1], best_match[2]


def verify_memo_consistency(
    memo: StructuredDecisionMemo,
    stats_table: dict[str, float],
) -> NumericConsistencyReport:
    """Audit every numeric claim in the structured memo against the canonical computed stats table."""
    text_sections = [
        ("headline", memo.headline),
        ("executive_summary", memo.executive_summary),
        ("experiment_validity_assessment", memo.experiment_validity_assessment),
        ("uplift_and_targeting_recommendation", memo.uplift_and_targeting_recommendation),
    ]
    for i, risk in enumerate(memo.key_risks):
        text_sections.append((f"key_risks[{i}]", risk))
    for i, action in enumerate(memo.next_actions):
        text_sections.append((f"next_actions[{i}]", action))

    matched_claims: list[MatchedClaim] = []
    mismatched_claims: list[MismatchedClaim] = []

    for section_name, text in text_sections:
        for match in _CLEAN_NUMBER_RE.finditer(text):
            raw_token = match.group(1)
            parsed = _parse_numeric_token(raw_token)
            if parsed is None:
                continue

            found = _matches_stat(parsed, raw_token, stats_table)
            start = max(0, match.start() - 25)
            end = min(len(text), match.end() + 25)
            snippet = text[start:end].strip()

            if found is not None:
                stat_key, stat_val = found
                matched_claims.append(
                    MatchedClaim(
                        raw_token=raw_token,
                        parsed_value=parsed,
                        matched_stat_key=stat_key,
                        matched_stat_value=stat_val,
                    )
                )
            else:
                mismatched_claims.append(
                    MismatchedClaim(
                        raw_token=raw_token,
                        parsed_value=parsed,
                        context=f"[{section_name}] ...{snippet}...",
                        reason="Number does not match any value in canonical stats_table within rounding tolerance.",
                    )
                )

    # Also validate structured cited_metrics explicitly
    for cited in memo.cited_metrics:
        token = f"{cited.value}"
        found = _matches_stat(cited.value, token, stats_table)
        if found is not None:
            matched_claims.append(
                MatchedClaim(
                    raw_token=f"{cited.name}={cited.value}{cited.unit}",
                    parsed_value=cited.value,
                    matched_stat_key=found[0],
                    matched_stat_value=found[1],
                )
            )
        else:
            mismatched_claims.append(
                MismatchedClaim(
                    raw_token=f"{cited.name}={cited.value}{cited.unit}",
                    parsed_value=cited.value,
                    context=f"[cited_metrics] {cited.name}",
                    reason="Cited metric value does not match canonical stats_table.",
                )
            )

    total = len(matched_claims) + len(mismatched_claims)
    passed = len(mismatched_claims) == 0 and total > 0

    if passed:
        summary = f"PASSED: All {total} numeric claims in the decision memo verified against computed statistics."
    elif total == 0:
        summary = "FAILED: Memo contained zero verifiable numeric claims."
    else:
        summary = (
            f"FAILED: {len(mismatched_claims)} of {total} numeric claims did not match "
            "computed statistics and were flagged as ungrounded."
        )

    return NumericConsistencyReport(
        passed=passed,
        total_numbers_checked=total,
        matched_count=len(matched_claims),
        matched_claims=matched_claims,
        mismatched_claims=mismatched_claims,
        summary=summary,
    )
