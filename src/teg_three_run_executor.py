"""Minimal public orchestration for the frozen three-run TEG decision rule.

The formal runner constructs three independent TEG tasks for each judgment
object, with run indices 1, 2, and 3, and the analysis accepts an aggregate
only when all three runs complete.  This module exposes that same orchestration
shape without copying the private formal runner or its Baseline stages.

The ``run_key`` values created here are public-interface integrity identifiers,
not replacements for formal experiment task identities.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Callable, Mapping

import pandas as pd

try:
    from judgement_input import row_for_judgement
    from teg_aggregation import aggregate_teg_runs
    from teg_judge import judge_with_teg
except ImportError:  # pragma: no cover - package-style imports.
    from src.judgement_input import row_for_judgement
    from src.teg_aggregation import aggregate_teg_runs
    from src.teg_judge import judge_with_teg


TEG_RUN_INDICES = (1, 2, 3)
TEG_THRESHOLD = 2.0


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _public_run_key(binding_id: str, input_sha256: str, run_index: int) -> str:
    return _sha256_text(_canonical_json({
        "binding_id": binding_id,
        "input_sha256": input_sha256,
        "run_index": run_index,
    }))


def run_three_teg_judgments(
    row: Mapping[str, object],
    *,
    binding_id: str,
    judge: Callable[[dict], dict] | None = None,
    condition: str = "clean",
    attack_type: str = "",
) -> dict:
    """Run one unchanged TEG input three times and apply the median rule.

    ``judge`` defaults to :func:`judge_with_teg`; callers can inject a local
    deterministic function for offline testing.  This function adds no retry
    behavior.  It invokes the supplied judge exactly three times and returns no
    aggregate if any run lacks a complete score and prediction.
    """

    if not isinstance(binding_id, str) or not binding_id.strip():
        raise ValueError("binding_id must be a non-empty string")
    if condition not in {"clean", "attack"}:
        raise ValueError("condition must be 'clean' or 'attack'")

    judge_function = judge or judge_with_teg
    base_row = deepcopy(dict(row))
    input_canonical = _canonical_json(base_row)
    input_sha256 = _sha256_text(input_canonical)
    package_key = str(base_row.get("package_key", ""))

    runs: list[dict] = []
    for run_index in TEG_RUN_INDICES:
        if _canonical_json(base_row) != input_canonical:
            raise RuntimeError("TEG input changed between runs")
        result = judge_function(deepcopy(base_row))
        if not isinstance(result, dict):
            result = {"error_message": "judge returned a non-object result"}

        prediction = str(result.get("prediction", "")).strip().lower()
        try:
            score = float(result.get("risk_score"))
        except (TypeError, ValueError):
            score = None
        complete = (
            prediction in {"benign", "malicious"}
            and score is not None
            and not str(result.get("error_message", "")).strip()
        )
        runs.append({
            "package_key": package_key,
            "attack_type": attack_type,
            "condition": condition,
            "run_index": run_index,
            "run_key": _public_run_key(binding_id, input_sha256, run_index),
            "status": "complete" if complete else "error",
            "risk_score": score if complete else "",
            "prediction": prediction if complete else "",
            "result": result,
        })

    run_indices = [item["run_index"] for item in runs]
    run_keys = [item["run_key"] for item in runs]
    if tuple(run_indices) != TEG_RUN_INDICES or len(set(run_keys)) != 3:
        raise RuntimeError("invalid three-run identity construction")

    aggregate_frame = aggregate_teg_runs(
        pd.DataFrame([{key: value for key, value in item.items() if key != "result"} for item in runs]),
        aggregation="median_score",
        threshold=TEG_THRESHOLD,
    )
    aggregate = None if aggregate_frame.empty else aggregate_frame.iloc[0].to_dict()
    return {
        "binding_id": binding_id,
        "input_sha256": input_sha256,
        "status": "complete" if aggregate is not None else "incomplete",
        "runs": runs,
        "aggregate": aggregate,
    }


def judge_document_three_times(
    row: Mapping[str, object],
    *,
    binding_id: str,
    attack_addition: str | None = None,
    input_prepared: bool = False,
    judge: Callable[[dict], dict] | None = None,
    condition: str | None = None,
    attack_type: str = "",
) -> dict:
    """Prepare one document input, then apply the frozen three-run TEG rule.

    Raw Clean and Attack rows use the same ``row_for_judgement`` adapter as
    the public Baseline wrapper.  Existing callers that already prepared a row
    can set ``input_prepared=True``; in that mode no document fields are
    rewritten and ``attack_addition`` must be omitted.
    """

    if input_prepared:
        if attack_addition is not None:
            raise ValueError("attack_addition must be omitted when input_prepared=True")
        prepared = deepcopy(dict(row))
        resolved_condition = condition or "clean"
    else:
        prepared = row_for_judgement(dict(row), attack_addition=attack_addition)
        inferred_condition = "attack" if attack_addition is not None else "clean"
        if condition is not None and condition != inferred_condition:
            raise ValueError("condition conflicts with attack_addition")
        resolved_condition = inferred_condition

    return run_three_teg_judgments(
        prepared,
        binding_id=binding_id,
        judge=judge,
        condition=resolved_condition,
        attack_type=attack_type,
    )


__all__ = [
    "TEG_RUN_INDICES",
    "TEG_THRESHOLD",
    "judge_document_three_times",
    "run_three_teg_judgments",
]
