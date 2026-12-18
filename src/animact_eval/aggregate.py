from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .scoring import ClipScore
from .taxonomy import OR_AXES, PROBE_MODES


def applicable_items(clip: ClipScore) -> List:
    return [i for i in clip.items if i.applicable and i.contributes_to_score and i.score is not None]


def axis_scores(clip: ClipScore) -> Dict[str, float]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for item in applicable_items(clip):
        grouped[item.axis].append(float(item.score))
    return {axis: sum(vals) / len(vals) for axis, vals in grouped.items()}


def clip_score(clip: ClipScore, weighting: str = "item") -> Optional[float]:
    items = applicable_items(clip)
    if not items:
        return None
    if weighting == "item":
        return sum(float(i.score) for i in items) / len(items)
    if weighting == "axis":
        per_axis = axis_scores(clip)
        return sum(per_axis.values()) / len(per_axis)
    raise ValueError(f"Unknown weighting {weighting!r}; expected 'item' or 'axis'")


def failed_axes(clip: ClipScore) -> Tuple[int, List[str]]:
    """Section 3.4 clean-pass rule.

    An axis fails if any scored item is not a clean Yes (Partial counts as a
    failure), except OR9 which passes when every beat has >=50% actions marked Yes.
    """
    grouped: Dict[str, List] = defaultdict(list)
    for item in applicable_items(clip):
        grouped[item.axis].append(item)

    failures: List[str] = []
    for axis, items in grouped.items():
        if axis == "OR9":
            by_beat: Dict[int, List[float]] = defaultdict(list)
            for it in items:
                by_beat[it.beat if it.beat is not None else 1].append(float(it.score))
            beat_ok = all(sum(1 for s in scores if s == 1.0) >= 0.5 * len(scores) for scores in by_beat.values())
            if not beat_ok:
                failures.append(axis)
        else:
            if any(float(it.score) < 1.0 for it in items):
                failures.append(axis)
    return len(failures), sorted(failures)


@dataclass
class ModelSummary:
    model_name: str
    n_clips: int
    mean_item_score: Optional[float]
    mean_axis_score: Optional[float]
    clean_clip_rate: Optional[float]
    median_failed_axes: Optional[float]
    axis_means: Dict[str, float]
    probe_means: Dict[str, float]
    reference_load_profile: Dict[str, Dict[int, float]]


def _mean(values: Iterable[float]) -> Optional[float]:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def _median(values: Iterable[float]) -> Optional[float]:
    vals = sorted(values)
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def summarize_models(clips: List[ClipScore]) -> List[ModelSummary]:
    by_model: Dict[str, List[ClipScore]] = defaultdict(list)
    for c in clips:
        by_model[c.model_name].append(c)

    summaries: List[ModelSummary] = []
    for model, model_clips in sorted(by_model.items()):
        axis_buckets: Dict[str, List[float]] = defaultdict(list)
        probe_buckets: Dict[str, List[float]] = defaultdict(list)
        load_buckets: Dict[str, Dict[int, List[float]]] = {
            "OR1": defaultdict(list), "OR3": defaultdict(list),
            "OR10": defaultdict(list), "OR14": defaultdict(list),
        }
        for c in model_clips:
            per_axis = axis_scores(c)
            for axis, val in per_axis.items():
                axis_buckets[axis].append(val)
                if axis.startswith("M"):
                    probe_buckets[axis].append(val)
            for axis in load_buckets:
                if axis in per_axis:
                    load_buckets[axis][c.reference_load].append(per_axis[axis])

        summaries.append(ModelSummary(
            model_name=model,
            n_clips=len(model_clips),
            mean_item_score=_mean(s for s in (clip_score(c, "item") for c in model_clips) if s is not None),
            mean_axis_score=_mean(s for s in (clip_score(c, "axis") for c in model_clips) if s is not None),
            clean_clip_rate=_mean(1.0 if failed_axes(c)[0] == 0 else 0.0 for c in model_clips),
            median_failed_axes=_median(failed_axes(c)[0] for c in model_clips),
            axis_means={ax: _mean(v) for ax, v in axis_buckets.items()},
            probe_means={m: _mean(probe_buckets[m]) for m in PROBE_MODES if m in probe_buckets},
            reference_load_profile={
                ax: {load: _mean(vals) for load, vals in sorted(loads.items())}
                for ax, loads in load_buckets.items()
            },
        ))

    summaries.sort(key=lambda s: (s.mean_item_score if s.mean_item_score is not None else -1.0), reverse=True)
    return summaries


def axis_display_name(axis: str) -> str:
    if axis in OR_AXES:
        return f"{axis} {OR_AXES[axis]}"
    if axis in PROBE_MODES:
        return f"{axis} {PROBE_MODES[axis].name}"
    return axis
