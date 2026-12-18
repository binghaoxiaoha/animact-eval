from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .schedule import BlockBuilder, ScheduleItem, build_schedule, iter_items
from .schema import StoryCard


@dataclass
class ScoredItem:
    key: str
    code: str
    axis: str
    nickname: str
    score: Optional[float]
    raw_label: Any = None
    rationale: str = ""
    applicable: bool = True
    contributes_to_score: bool = True
    beat: Optional[int] = None
    object_name: Optional[str] = None


@dataclass
class ClipScore:
    task_id: str
    model_name: str
    judge_name: str = "unknown"
    major_mode: str = ""
    reference_load: int = 0
    prompt_length: int = 0
    items: List[ScoredItem] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "judge_name": self.judge_name,
            "major_mode": self.major_mode,
            "reference_load": self.reference_load,
            "prompt_length": self.prompt_length,
            "items": [asdict(i) for i in self.items],
            "warnings": self.warnings,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClipScore":
        items = [ScoredItem(**i) for i in data.get("items", [])]
        return cls(
            task_id=data["task_id"],
            model_name=data["model_name"],
            judge_name=data.get("judge_name", "unknown"),
            major_mode=data.get("major_mode", ""),
            reference_load=int(data.get("reference_load", 0)),
            prompt_length=int(data.get("prompt_length", 0)),
            items=items,
            warnings=list(data.get("warnings", [])),
        )


def parse_judge_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    payload = json.loads(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), list):
        raise ValueError("Judge output must be a JSON object with an 'answers' list")
    return payload


def _index_answers(answers: List[Dict[str, Any]]) -> Tuple[Dict[Tuple[str, int, Optional[str]], Dict[str, Any]], Dict[Tuple[str, int], List[Dict[str, Any]]]]:
    exact: Dict[Tuple[str, int, Optional[str]], Dict[str, Any]] = {}
    by_item: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for ans in answers:
        if not isinstance(ans, dict) or "block" not in ans or "item" not in ans:
            continue
        try:
            key2 = (str(ans["block"]), int(ans["item"]))
        except (TypeError, ValueError):
            continue
        obj = ans.get("object")
        obj_str = str(obj) if obj is not None else None
        exact[(key2[0], key2[1], obj_str)] = ans
        by_item.setdefault(key2, []).append(ans)
    return exact, by_item


def _lookup_answer(item: ScheduleItem, exact: Dict, by_item: Dict) -> Optional[Dict[str, Any]]:
    key3 = (item.block, item.item, item.object_name)
    if key3 in exact:
        return exact[key3]
    candidates = by_item.get((item.block, item.item), [])
    if len(candidates) == 1:
        return candidates[0]
    if item.object_name:
        for c in candidates:
            if str(c.get("object", "")).strip() == item.object_name.strip():
                return c
    return None


def _is_empty_text(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in ("", "none", "n/a", "na", "null", "nothing", "no changes", "nothing wrong")


def score_clip_response(
    story: StoryCard,
    model_name: str,
    response: Dict[str, Any] | str,
    blocks: Optional[List[BlockBuilder]] = None,
    judge_name: str = "unknown",
) -> ClipScore:
    blocks = blocks or build_schedule(story)
    payload = parse_judge_json(response) if isinstance(response, str) else response
    exact, by_item = _index_answers(payload.get("answers", []))
    items = iter_items(blocks)

    clip = ClipScore(
        task_id=story.task_id,
        model_name=model_name,
        judge_name=judge_name,
        major_mode=story.major_mode,
        reference_load=story.reference_load,
        prompt_length=len(story.story_prompt.split()),
    )

    single_choices: Dict[str, Tuple[Optional[int], Optional[str]]] = {}
    free_texts: Dict[str, Any] = {}

    for item in items:
        ans = _lookup_answer(item, exact, by_item)
        if ans is None:
            clip.warnings.append(f"Missing answer for {item.key}")
            single_choices[item.key] = (None, None)
            if item.kind != "free_text":
                clip.items.append(ScoredItem(
                    key=item.key, code=item.code, axis=item.axis, nickname=item.nickname,
                    score=None, applicable=False, contributes_to_score=item.contributes_to_score,
                    beat=item.beat, object_name=item.object_name,
                ))
            continue

        rationale = str(ans.get("rationale", ""))[:300]

        if item.kind == "single":
            choice = ans.get("choice")
            try:
                choice_num = int(choice)
                label, score = item.options[choice_num - 1] if 1 <= choice_num <= len(item.options) else (None, None)
            except (TypeError, ValueError):
                choice_num, label, score = None, None, None
            if score is None:
                clip.warnings.append(f"Invalid choice {choice!r} for {item.key}")
            single_choices[item.key] = (choice_num, label)
            clip.items.append(ScoredItem(
                key=item.key, code=item.code, axis=item.axis, nickname=item.nickname,
                score=score, raw_label=label, rationale=rationale,
                applicable=score is not None, contributes_to_score=item.contributes_to_score,
                object_name=item.object_name,
            ))

        elif item.kind in ("checklist", "per_object_checklist"):
            raw_choices = ans.get("choices")
            if not isinstance(raw_choices, list) or not raw_choices:
                clip.warnings.append(f"Checklist {item.key} must be a non-empty list of option numbers")
                raw_choices = []
            selected = set()
            for c in raw_choices:
                try:
                    selected.add(int(c))
                except (TypeError, ValueError):
                    continue
            max_opt = len(item.checklist_options)
            nothing_num = max_opt + 1
            if nothing_num in selected and len(selected) > 1:
                clip.warnings.append(f"Checklist {item.key} selected both 'Nothing wrong' and failure options")
            for idx, (opt_key, _) in enumerate(item.checklist_options, 1):
                failed = idx in selected
                sub_key = f"{item.key}#{opt_key}"
                clip.items.append(ScoredItem(
                    key=sub_key, code=f"{item.code}.{opt_key}", axis=item.axis,
                    nickname=f"{item.nickname}: {opt_key}",
                    score=0.0 if failed else 1.0,
                    raw_label="failed" if failed else "ok",
                    rationale=rationale, applicable=True,
                    contributes_to_score=item.contributes_to_score,
                    object_name=item.object_name,
                ))

        elif item.kind == "action":
            happened = ans.get("did_it_happen")
            try:
                happened_num = int(happened)
            except (TypeError, ValueError):
                happened_num = None
            happened_label = {1: "Yes", 2: "No"}.get(happened_num)
            happened_score = {1: 1.0, 2: 0.0}.get(happened_num)
            if happened_score is None:
                clip.warnings.append(f"Invalid did_it_happen {happened!r} for {item.key}")
            clip.items.append(ScoredItem(
                key=f"{item.key}#happened", code="OR9", axis="OR9", nickname="Action coverage",
                score=happened_score, raw_label=happened_label, rationale=rationale,
                applicable=happened_score is not None, beat=item.beat, object_name=item.object_name,
            ))

            visible = ans.get("could_you_see_it")
            if happened_num != 1:
                clip.items.append(ScoredItem(
                    key=f"{item.key}#visible", code="OR13", axis="OR13", nickname="Action staging",
                    score=None, raw_label=None, rationale=rationale,
                    applicable=False, beat=item.beat, object_name=item.object_name,
                ))
            else:
                try:
                    vis_num = int(visible)
                    vis_map = {1: ("Yes", 1.0), 2: ("Partial", 0.5), 3: ("No", 0.0)}
                    vis_label, vis_score = vis_map.get(vis_num, (None, None))
                except (TypeError, ValueError):
                    vis_label, vis_score = None, None
                if vis_score is None:
                    clip.warnings.append(f"Missing/invalid could_you_see_it for occurred action {item.key}")
                clip.items.append(ScoredItem(
                    key=f"{item.key}#visible", code="OR13", axis="OR13", nickname="Action staging",
                    score=vis_score, raw_label=vis_label, rationale=rationale,
                    applicable=vis_score is not None, beat=item.beat, object_name=item.object_name,
                ))

        elif item.kind == "free_text":
            free_texts[item.code] = ans.get("text")

    for item in clip.items:
        sched = next((s for s in items if s.key == item.key and s.conditional_on_item is not None), None)
        if sched and sched.conditional_on_code == "M3.1":
            parent_key = f"{sched.block}:{sched.conditional_on_item}:{sched.object_name}"
            _, parent_label = single_choices.get(parent_key, (None, None))
            if parent_label != "Yes":
                item.applicable = False

    extra_changed = free_texts.get("OR10.extra_changed")
    extra_missing = free_texts.get("OR10.extra_missing")
    if extra_changed is not None or extra_missing is not None:
        clean_extra = _is_empty_text(extra_changed) and _is_empty_text(extra_missing)
        clip.items.append(ScoredItem(
            key="extra_content:derived#extra-changed-or-missing",
            code="OR10.extra-changed-or-missing",
            axis="OR10",
            nickname="Unlisted detail changed or missing",
            score=1.0 if clean_extra else 0.0,
            raw_label="none" if clean_extra else f"changed={extra_changed!r}; missing={extra_missing!r}",
            applicable=True,
        ))

    return clip
