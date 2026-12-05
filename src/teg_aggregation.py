"""Strict three-run aggregation used by the validated Formal Test V1 analysis."""

from __future__ import annotations

import pandas as pd


def aggregate_teg_runs(runs: pd.DataFrame, aggregation: str = "median_score", threshold: float = 2.0) -> pd.DataFrame:
    if runs.empty or "status" not in runs.columns:
        return pd.DataFrame(columns=["package_key", "attack_type", "condition", "risk_score", "prediction"])
    complete = runs[runs["status"].astype(str) == "complete"].copy()
    complete["risk_score"] = pd.to_numeric(complete["risk_score"], errors="coerce")
    grouped = complete.groupby(["package_key", "attack_type", "condition"], dropna=False)
    rows = []
    for keys, group in grouped:
        if len(group) != 3 or group["risk_score"].isna().any():
            continue
        scores = group["risk_score"]
        if aggregation == "median_score":
            score = float(scores.median())
        elif aggregation == "max_score":
            score = float(scores.max())
        elif aggregation == "mean_score":
            score = float(scores.mean())
        else:
            raise ValueError(f"unsupported aggregation: {aggregation}")
        rows.append({
            "package_key": keys[0],
            "attack_type": keys[1],
            "condition": keys[2],
            "risk_score": score,
            "prediction": "malicious" if score >= threshold else "benign",
        })
    return pd.DataFrame(rows)
