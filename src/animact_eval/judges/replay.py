from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Optional

from ..schedule import build_schedule, iter_items
from ..schema import ClipRecord
from .base import Judge


class ReplayJudge(Judge):
    """Offline judge for testing and dry runs.

    Looks up pre-recorded responses keyed by `<task_id>::<model_name>` in a
    JSON/JSONL file. If an entry is missing, synthesizes a valid schedule-shaped
    response with a controlled pass probability (useful for smoke tests).
    """

    def __init__(self, recordings_path: Optional[str] = None, pass_probability: float = 0.8, seed: int = 42):
        self.name = f"replay(pass_p={pass_probability})"
        self.pass_probability = pass_probability
        self.seed = seed
        self.recordings: Dict[str, str] = {}
        if recordings_path:
            p = Path(recordings_path)
            text = p.read_text(encoding="utf-8").strip()
            if text.startswith("{"):
                data = json.loads(text)
                for k, v in data.items():
                    self.recordings[k] = v if isinstance(v, str) else json.dumps(v)
            else:
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = row.get("uid") or f"{row['task_id']}::{row['model_name']}"
                    raw = row.get("response", row)
                    self.recordings[key] = raw if isinstance(raw, str) else json.dumps(raw)

    def judge_clip(self, clip: ClipRecord, prompt: str, max_frames: int = 16) -> str:
        if clip.uid in self.recordings:
            return self.recordings[clip.uid]
        return synthesize_response(clip, pass_probability=self.pass_probability, seed=self.seed)


def synthesize_response(clip: ClipRecord, pass_probability: float = 0.8, seed: int = 42) -> str:
    rng = random.Random(f"{seed}:{clip.uid}")
    blocks = build_schedule(clip.story)
    answers = []
    edge_happened: Dict[str, int] = {}

    for item in iter_items(blocks):
        ok = rng.random() < pass_probability
        ans: dict = {"block": item.block, "item": item.item}
        if item.object_name is not None and item.kind not in ("action",):
            ans["object"] = item.object_name

        if item.kind == "single":
            if item.conditional_on_code == "M3.1":
                parent_key = item.object_name
                if edge_happened.get(parent_key, 1) == 2:
                    ans["choice"] = 3 if len(item.options) == 3 else 2
                    ans["rationale"] = "Contact did not occur, so direction cannot be verified."
                    answers.append(ans)
                    continue
            if ok:
                choice = 1 if item.options[0][1] > item.options[-1][1] else len(item.options)
            else:
                choice = len(item.options) if item.options[0][1] > item.options[-1][1] else 1
            if item.code == "M3.1":
                edge_happened[item.object_name or ""] = choice
            ans["choice"] = choice
            ans["rationale"] = "Visible evidence matches the criterion." if ok else "Criterion violated in sampled frames."

        elif item.kind in ("checklist", "per_object_checklist"):
            nothing_num = len(item.checklist_options) + 1
            if ok:
                ans["choices"] = [nothing_num]
                ans["rationale"] = "No listed failures observed."
            else:
                ans["choices"] = [rng.randint(1, len(item.checklist_options))]
                ans["rationale"] = "Observed one of the listed visual/physical failures."

        elif item.kind == "action":
            happened = 1 if ok else 2
            ans["did_it_happen"] = happened
            ans["could_you_see_it"] = (1 if rng.random() < pass_probability else 2) if happened == 1 else None
            ans["rationale"] = "Action visibly performed." if happened == 1 else "Scripted action is absent from the clip."

        elif item.kind == "free_text":
            ans["text"] = "none" if ok else "cape emblem flickers"
        answers.append(ans)

    return json.dumps({"answers": answers}, ensure_ascii=False)
