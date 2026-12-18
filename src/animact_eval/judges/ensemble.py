from __future__ import annotations

from collections import Counter
from typing import Dict, List

from ..scoring import parse_judge_json
from ..schema import ClipRecord
from .base import Judge


def majority_vote_responses(responses: List[str]) -> str:
    """Item-level majority vote over multiple judge JSON outputs (Majority-of-3 in Table 1)."""
    parsed = [parse_judge_json(r) for r in responses]
    buckets: Dict[tuple, List[dict]] = {}
    order: List[tuple] = []
    for p in parsed:
        for ans in p["answers"]:
            key = (ans.get("block"), ans.get("item"), ans.get("object"))
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append(ans)

    merged = []
    for key in order:
        group = buckets[key]
        first = dict(group[0])
        if "choices" in first:
            counts: Counter = Counter()
            for g in group:
                counts.update(set(g.get("choices", [])))
            threshold = len(group) / 2.0
            first["choices"] = sorted(c for c, n in counts.items() if n > threshold)
            if not first["choices"]:
                first["choices"] = Counter(tuple(sorted(g.get("choices", []))) for g in group).most_common(1)[0][0]
                first["choices"] = list(first["choices"])
        elif "choice" in first:
            first["choice"] = Counter(g.get("choice") for g in group).most_common(1)[0][0]
        elif "did_it_happen" in first:
            first["did_it_happen"] = Counter(g.get("did_it_happen") for g in group).most_common(1)[0][0]
            vis = [g.get("could_you_see_it") for g in group if g.get("could_you_see_it") is not None]
            first["could_you_see_it"] = Counter(vis).most_common(1)[0][0] if vis else None
        merged.append(first)

    import json
    return json.dumps({"answers": merged}, ensure_ascii=False)


class EnsembleJudge(Judge):
    def __init__(self, judges: List[Judge]):
        if not judges:
            raise ValueError("EnsembleJudge requires at least one judge")
        self.judges = judges
        self.name = "majority:" + "+".join(j.name for j in judges)

    def judge_clip(self, clip: ClipRecord, prompt: str, max_frames: int = 16) -> str:
        responses = [j.judge_clip(clip, prompt, max_frames=max_frames) for j in self.judges]
        return majority_vote_responses(responses)
