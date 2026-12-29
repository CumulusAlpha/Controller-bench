"""Stratified metric aggregation (by skill, split, chain length, perturbation ladder) & Markdown tables."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from ..core.types import EpisodeResult


def _safe_mean(values: list[float]) -> float:
    clean = [v for v in values if not math.isnan(v) and not math.isinf(v)]
    return float(np.mean(clean)) if clean else 0.0


def compute_robustness_auc(severity_to_sr: dict[float, float]) -> float:
    """Compute normalized Area Under the Success-vs-Severity curve in [0, 1]."""
    if not severity_to_sr:
        return 0.0
    pts = sorted(severity_to_sr.items(), key=lambda kv: kv[0])
    if len(pts) == 1:
        return float(pts[0][1])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    span = float(xs[-1] - xs[0])
    if span <= 1e-12:
        return float(np.mean(ys))
    area = float(np.trapezoid(ys, xs))
    return float(area / span)


def _group_summary(results: list[EpisodeResult]) -> dict[str, float]:
    n = len(results)
    if n == 0:
        return {"count": 0.0}
    return {
        "count": float(n),
        "success_rate": _safe_mean([1.0 if r.success else 0.0 for r in results]),
        "drop_rate": _safe_mean([1.0 if r.dropped else 0.0 for r in results]),
        "pos_error_m": _safe_mean([r.final_pos_error_m for r in results]),
        "rot_error_rad": _safe_mean([r.final_rot_error_rad for r in results]),
        "rot_error_deg": _safe_mean([math.degrees(r.final_rot_error_rad) for r in results]),
        "action_smoothness": _safe_mean([r.mean_action_smoothness for r in results]),
    }


def _stratify(results: list[EpisodeResult], key_fn) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[EpisodeResult]] = defaultdict(list)
    for r in results:
        buckets[str(key_fn(r))].append(r)
    return {k: _group_summary(v) for k, v in sorted(buckets.items())}


def aggregate_track1(results: list[EpisodeResult]) -> dict[str, Any]:
    return {
        "overall": _group_summary(results),
        "by_skill": _stratify(results, lambda r: r.skill),
        "by_split": _stratify(results, lambda r: r.split.value),
        "by_source_dataset": _stratify(results, lambda r: r.source_dataset),
    }


def aggregate_track2(results: list[EpisodeResult]) -> dict[str, Any]:
    base = _group_summary(results)
    if results:
        total_g = sum(r.total_goals for r in results)
        completed_g = sum(r.goals_completed for r in results)
        base["chain_sr"] = base["success_rate"]
        base["stage_sr"] = float(completed_g / max(1, total_g))
        base["prefix_score"] = _safe_mean([r.metrics.get("prefix_ratio", 0.0) for r in results])
        base["msbf"] = _safe_mean([float(r.goals_completed) for r in results])

    by_k: dict[str, dict[str, float]] = {}
    k_buckets: dict[int, list[EpisodeResult]] = defaultdict(list)
    for r in results:
        k_buckets[r.total_goals].append(r)
    for k, items in sorted(k_buckets.items()):
        s = _group_summary(items)
        s["chain_sr"] = s["success_rate"]
        s["prefix_score"] = _safe_mean([x.metrics.get("prefix_ratio", 0.0) for x in items])
        s["msbf"] = _safe_mean([float(x.goals_completed) for x in items])
        by_k[f"K={k}"] = s

    return {
        "overall": base,
        "by_chain_length": by_k,
        "by_split": _stratify(results, lambda r: r.split.value),
        "by_source_dataset": _stratify(results, lambda r: r.source_dataset),
    }


def aggregate_track3(results: list[EpisodeResult]) -> dict[str, Any]:
    base = _group_summary(results)
    by_suite: dict[str, dict[str, float]] = {}
    suite_buckets: dict[str, list[EpisodeResult]] = defaultdict(list)
    severity_buckets: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in results:
        suite = str(r.metadata.get("sub_suite", "unknown"))
        suite_buckets[suite].append(r)
        sev = float(r.metadata.get("severity", 1.0))
        severity_buckets[suite][sev].append(1.0 if r.success else 0.0)

    for suite, items in sorted(suite_buckets.items()):
        s = _group_summary(items)
        sw_vals = [x.metrics["goal_switch_success"] for x in items if "goal_switch_success" in x.metrics]
        lat_vals = [x.metrics["response_latency_s"] for x in items if "response_latency_s" in x.metrics]
        settle_vals = [x.metrics["settling_time_s"] for x in items if "settling_time_s" in x.metrics]
        rec_vals = [x.metrics["recovery_success"] for x in items if "recovery_success" in x.metrics]
        if sw_vals:
            s["goal_switch_sr"] = _safe_mean(sw_vals)
        if lat_vals:
            s["response_latency_s"] = _safe_mean(lat_vals)
        if settle_vals:
            s["settling_time_s"] = _safe_mean(settle_vals)
        if rec_vals:
            s["recovery_sr"] = _safe_mean(rec_vals)
        sev_curve = {sev: _safe_mean(vals) for sev, vals in severity_buckets[suite].items()}
        s["robustness_auc"] = compute_robustness_auc(sev_curve)
        by_suite[suite] = s

    all_aucs = [v["robustness_auc"] for v in by_suite.values() if "robustness_auc" in v]
    base["mean_robustness_auc"] = _safe_mean(all_aucs)

    return {
        "overall": base,
        "by_sub_suite": by_suite,
        "by_split": _stratify(results, lambda r: r.split.value),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render an evaluation JSON report into a clean taxonomy-tagged Markdown leaderboard summary."""
    lines: list[str] = []
    track = report.get("track", "unknown")
    ctrl = report.get("controller", {})
    lines.append(f"# Controller-bench Evaluation Report — `{track}`")
    lines.append("")
    lines.append(f"- **Controller**: `{ctrl.get('name', 'unknown')}` (`v{ctrl.get('version', '0.1.0')}`)")
    if "agent" in report:
        lines.append(f"- **Agent**: `{report['agent']}`")
    lines.append(f"- **Leaderboard Bucket**: `{report.get('leaderboard_bucket', '')}`")
    lines.append(f"- **Sim Backend**: `{report.get('sim_backend', 'unilab[motrix]')}`")
    lines.append(f"- **Episodes Evaluated**: `{report.get('num_episodes', 0)}`")
    lines.append("")

    summary = report.get("summary", {})
    overall = summary.get("overall", {})
    if overall:
        lines.append("## Overall Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        for k, v in overall.items():
            lines.append(f"| `{k}` | {v:.4f} |" if isinstance(v, float) else f"| `{k}` | {v} |")
        lines.append("")

    for section_key in ("by_task", "by_skill", "by_chain_length", "by_sub_suite", "by_split", "by_source_dataset"):
        sec = summary.get(section_key)
        if not sec:
            continue
        title = section_key.replace("_", " ").title()
        lines.append(f"## {title}")
        lines.append("")
        sample_cols = list(next(iter(sec.values())).keys())
        lines.append("| Group | " + " | ".join(sample_cols) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(sample_cols)) + " |")
        for grp, vals in sec.items():
            row = [
                f"{vals.get(c, 0.0):.4f}" if isinstance(vals.get(c), float) else str(vals.get(c, ""))
                for c in sample_cols
            ]
            lines.append(f"| `{grp}` | " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines)
