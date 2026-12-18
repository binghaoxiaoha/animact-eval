from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .aggregate import axis_display_name, axis_scores, failed_axes, summarize_models
from .scoring import ClipScore
from .stats import pairwise_model_tests, partial_spearman
from .taxonomy import OR_AXES, PROBE_MODES


def _fmt(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "-"


def reference_load_partial_correlations(clips: List[ClipScore]) -> Dict[str, Optional[float]]:
    loads, lengths = [], []
    scores_by_axis: Dict[str, List[float]] = defaultdict(list)
    for c in clips:
        per_axis = axis_scores(c)
        loads.append(c.reference_load)
        lengths.append(c.prompt_length)
        for ax in ("OR1", "OR3", "OR10", "OR14"):
            scores_by_axis[ax].append(per_axis.get(ax, float("nan")))

    out: Dict[str, Optional[float]] = {}
    for ax, vals in scores_by_axis.items():
        xs, ys, zs = [], [], []
        for load, length, v in zip(loads, lengths, vals):
            if v == v:
                xs.append(float(load))
                ys.append(v)
                zs.append(float(length))
        out[ax] = partial_spearman(xs, ys, zs)
    return out


def failure_distribution(clips: List[ClipScore], forgive_top_k: int = 10) -> Dict:
    counts = [failed_axes(c)[0] for c in clips]
    axis_fail_freq: Counter = Counter()
    for c in clips:
        _, axes = failed_axes(c)
        axis_fail_freq.update(axes)
    most_common = [ax for ax, _ in axis_fail_freq.most_common(forgive_top_k)]

    curve = []
    forgiven: set = set()
    for k in range(len(most_common) + 1):
        clean = 0
        for c in clips:
            _, axes = failed_axes(c)
            if not any(ax not in forgiven for ax in axes):
                clean += 1
        curve.append({
            "k": k,
            "forgiven_axis": most_common[k - 1] if k > 0 else None,
            "clean_clip_rate": (clean / len(clips)) if clips else None,
        })
        if k < len(most_common):
            forgiven.add(most_common[k])

    hist = dict(sorted(Counter(counts).items()))
    return {
        "n_clips": len(clips),
        "clean_clip_rate": (sum(1 for n in counts if n == 0) / len(counts)) if counts else None,
        "failed_axis_histogram": hist,
        "most_failed_axes": axis_fail_freq.most_common(forgive_top_k),
        "cumulative_forgiveness_curve": curve,
    }


def build_report(clips: List[ClipScore], n_resamples: int = 1000, seed: int = 42) -> Dict:
    summaries = summarize_models(clips)
    return {
        "n_clips": len(clips),
        "n_stories": len({c.task_id for c in clips}),
        "models": [asdict(s) for s in summaries],
        "pairwise_significance": pairwise_model_tests(clips, "item", n_resamples=n_resamples, seed=seed),
        "failures": failure_distribution(clips),
        "reference_load_partial_spearman": reference_load_partial_correlations(clips),
    }


def render_markdown(report: Dict) -> str:
    lines = [
        "# ANIMACT Evaluation Report",
        "",
        f"Evaluated **{report['n_clips']} clips** across **{report['n_stories']} stories**.",
        "",
        "## 1. Model Leaderboard (Overall Rubric)",
        "",
        "| Rank | Model | Clips | Mean Score (item-weighted) | Mean Score (axis-weighted) | Clean-Clip Rate | Median Failed Axes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, m in enumerate(report["models"], 1):
        lines.append(
            f"| {idx} | {m['model_name']} | {m['n_clips']} | {_fmt(m['mean_item_score'])} | "
            f"{_fmt(m['mean_axis_score'])} | {_fmt(m['clean_clip_rate'])} | {_fmt(m['median_failed_axes'], 1)} |"
        )

    models = [m["model_name"] for m in report["models"]]
    lines += ["", "## 2. Overall Criteria (OR1–OR14)", "", "| Axis | " + " | ".join(models) + " |", "| --- | " + " | ".join("---" for _ in models) + " |"]
    for axis in sorted(OR_AXES, key=lambda x: int(x[2:])):
        row = [axis_display_name(axis)] + [_fmt(m["axis_means"].get(axis)) for m in report["models"]]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## 3. Targeted Capability Probes (M1–M8)", "", "| Probe | " + " | ".join(models) + " |", "| --- | " + " | ".join("---" for _ in models) + " |"]
    for mode in sorted(PROBE_MODES):
        row = [axis_display_name(mode)] + [_fmt(m["probe_means"].get(mode)) for m in report["models"]]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 4. Pairwise Statistical Separation (Story Bootstrap + Holm Correction)",
        "",
        "Following Appendix B (Table 7), a leaderboard is a **partial order**: adjacent models whose Holm-adjusted p >= 0.05 cannot be reliably distinguished.",
        "",
        "| Adjacent Pair | Delta Mean Clip Score | Holm p | Verdict |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["pairwise_significance"].get("adjacent", []):
        lines.append(f"| {row['pair']} | {_fmt(row['delta'])} | {_fmt(row['p_holm'])} | {row['verdict']} |")

    fail = report["failures"]
    lines += [
        "",
        "## 5. Failure Accumulation Across Axes",
        "",
        f"- **Clean-clip rate** (0 failed axes): **{_fmt(fail['clean_clip_rate'])}**",
        "",
        "| k Most-Frequent Axes Forgiven | Axis Forgiven at Step k | Clean-Clip Rate |",
        "| --- | --- | --- |",
    ]
    for row in fail["cumulative_forgiveness_curve"]:
        lines.append(f"| {row['k']} | {row['forgiven_axis'] or '-'} | {_fmt(row['clean_clip_rate'])} |")

    lines += [
        "",
        "## 6. Reference Load vs. Prompt Length (Partial Spearman)",
        "",
        "Controls for prompt word count (rank-residualized), following Section 3.3 / Appendix B.",
        "",
        "| Axis | Partial Spearman with Reference Load |",
        "| --- | --- |",
    ]
    for ax, rho in report["reference_load_partial_spearman"].items():
        lines.append(f"| {axis_display_name(ax)} | {_fmt(rho)} |")

    return "\n".join(lines) + "\n"


def write_report(clips: List[ClipScore], output_dir: str | Path, n_resamples: int = 1000, seed: int = 42) -> Dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = build_report(clips, n_resamples=n_resamples, seed=seed)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report
