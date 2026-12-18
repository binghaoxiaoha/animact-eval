from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from .schema import StoryCard
from .taxonomy import (
    NOTHING_WRONG,
    OR_QUESTIONS,
    PROBE_MODES,
    YES_NO,
    YES_PARTIAL_NO,
    QuestionDef,
)


@dataclass(frozen=True)
class ScheduleItem:
    block: str
    item: int
    code: str
    axis: str
    nickname: str
    prompt_text: str
    kind: str
    options: Tuple[Tuple[str, float], ...] = ()
    checklist_options: Tuple[Tuple[str, str], ...] = ()
    object_name: Optional[str] = None
    beat: Optional[int] = None
    conditional_on_code: Optional[str] = None
    conditional_on_item: Optional[int] = None
    contributes_to_score: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        if self.object_name is not None:
            return f"{self.block}:{self.item}:{self.object_name}"
        return f"{self.block}:{self.item}"

    def format_for_prompt(self) -> str:
        target = f" [{self.object_name}]" if self.object_name else ""
        lines = [f"Item {self.item}{target}: {self.prompt_text}"]
        if self.kind == "single":
            opts = " / ".join(f"{i}. {label}" for i, (label, _) in enumerate(self.options, 1))
            lines.append(f"  Options: {opts}")
        elif self.kind in ("checklist", "per_object_checklist"):
            for i, (_, desc) in enumerate(self.checklist_options, 1):
                lines.append(f"  {i}. {desc}")
            lines.append(f"  {len(self.checklist_options) + 1}. Nothing wrong (none of the above occur)")
        elif self.kind == "action":
            lines.append("  - did_it_happen: 1. Yes / 2. No")
            lines.append("  - could_you_see_it: 1. Yes / 2. Partial / 3. No (return null if did_it_happen = 2)")
        elif self.kind == "free_text":
            lines.append("  Return text describing what you see, or 'none'.")
        return "\n".join(lines)


@dataclass
class BlockBuilder:
    name: str
    items: List[ScheduleItem] = field(default_factory=list)

    def add(self, code: str, axis: str, nickname: str, prompt_text: str, kind: str, **kwargs: Any) -> ScheduleItem:
        item = ScheduleItem(
            block=self.name,
            item=len(self.items) + 1,
            code=code,
            axis=axis,
            nickname=nickname,
            prompt_text=prompt_text,
            kind=kind,
            **kwargs,
        )
        self.items.append(item)
        return item


def build_schedule(story: StoryCard) -> List[BlockBuilder]:
    entities = story.entity_map()
    target = entities[story.target_character_id] if story.target_character_id in entities else story.cast[0]

    presence = BlockBuilder("cast_presence")
    for e in story.cast:
        presence.add("OR1", "OR1", "Cast & props present",
                     f"Is {e.id} ({e.visible_description}) present in the clip AND the correct entity?",
                     "single", options=YES_NO, object_name=e.id)
    for p in story.props:
        holder = f" (expected with {p.held_by})" if p.held_by else ""
        presence.add("OR1", "OR1", "Cast & props present",
                     f"Is the prop {p.id} ({p.visible_description}){holder} present and with the right character?",
                     "single", options=YES_NO, object_name=p.id)

    counts = BlockBuilder("cast_count")
    for c in story.cast:
        counts.add("OR4", "OR4", "Cast count",
                   f"Does {c.id} appear as exactly one instance (not duplicated and not silently missing)?",
                   "single", options=YES_NO, object_name=c.id)

    identity = BlockBuilder("appearance")
    q3 = OR_QUESTIONS["OR3"]
    identity.add(q3.code, q3.axis, q3.nickname, q3.text, "checklist", checklist_options=q3.checklist_options)

    details = BlockBuilder("fine_details")
    for e in (*story.cast, *story.props):
        for detail in e.must_not_change:
            details.add("OR10", "OR10", "Fine details",
                        f"Check {e.id}: is this must-not-change detail preserved vs the reference sheet? Detail: \"{detail}\"",
                        "single", options=YES_NO, object_name=f"{e.id}: {detail}")

    extra = BlockBuilder("extra_content")
    extra.add("OR10.extra_changed", "OR10", "Listed detail changed",
              "List any listed must-not-change detail that visibly changed or broke in the clip (or 'none').",
              "free_text", contributes_to_score=False)
    extra.add("OR10.extra_missing", "OR10", "Unlisted detail changed or missing",
              "List any other noticeable visual detail on a character or prop that changed or went missing (or 'none').",
              "free_text", contributes_to_score=False)

    spatial = BlockBuilder("spatial")
    q5 = OR_QUESTIONS["OR5"]
    spatial.add(q5.code, q5.axis, q5.nickname, q5.text, "single", options=q5.options)
    q6 = OR_QUESTIONS["OR6"]
    spatial.add(q6.code, q6.axis, q6.nickname, q6.text, "checklist", checklist_options=q6.checklist_options)

    props_block = BlockBuilder("prop_steady")
    q14 = OR_QUESTIONS["OR14"]
    for p in story.props:
        props_block.add(q14.code, q14.axis, q14.nickname, q14.text, "per_object_checklist",
                        checklist_options=q14.checklist_options, object_name=f"{p.id} ({p.visible_description})")

    actions = BlockBuilder("actions")
    for idx, act in enumerate(story.key_actions, 1):
        actions.add("OR9", "OR9", "Action coverage", act.description, "action",
                    object_name=act.description, beat=act.beat, meta={"action_index": idx})

    capability = BlockBuilder("capability")
    mode = PROBE_MODES[story.major_mode]
    edge_parents: List[ScheduleItem] = []
    for q in mode.questions:
        if story.major_mode == "M3" and q.code in ("M3.1", "M3.2"):
            if q.code == "M3.2":
                for parent in edge_parents:
                    capability.add(q.code, q.axis, q.nickname, q.text, "single",
                                   options=q.options, object_name=parent.object_name,
                                   conditional_on_code="M3.1", conditional_on_item=parent.item,
                                   contributes_to_score=q.contributes_to_score)
            else:
                for edge in story.interaction_graph:
                    src = entities[edge.source].visible_description if edge.source in entities else edge.source
                    dst = entities[edge.target].visible_description if edge.target in entities else edge.target
                    desc = f"{src} -> {dst}: {edge.action}"
                    parent = capability.add(q.code, q.axis, q.nickname, q.text, "single",
                                            options=q.options, object_name=desc,
                                            meta={"source": edge.source, "target": edge.target, "action": edge.action})
                    edge_parents.append(parent)
        elif q.code == "M8.1":
            for c in story.cast:
                capability.add(q.code, q.axis, q.nickname, q.text, "single",
                               options=q.options, object_name=f"{c.id} ({c.visible_description})")
        elif q.code == "M8.2" and not story.props:
            continue
        elif q.code == "M1.4" and len(story.cast) < 2:
            continue
        else:
            capability.add(q.code, q.axis, q.nickname, f"[Target: {target.id} ({target.visible_description})] {q.text}",
                           "single", options=q.options, contributes_to_score=q.contributes_to_score)

    motion = BlockBuilder("motion_physics")
    for code in ("OR2", "OR11", "OR12"):
        q = OR_QUESTIONS[code]
        motion.add(q.code, q.axis, q.nickname, q.text, "single", options=q.options)

    within = BlockBuilder("within_shot")
    q7 = OR_QUESTIONS["OR7"]
    within.add(q7.code, q7.axis, q7.nickname, q7.text, "checklist", checklist_options=q7.checklist_options)

    across = BlockBuilder("across_cut")
    q8 = OR_QUESTIONS["OR8"]
    across.add(q8.code, q8.axis, q8.nickname, q8.text, "single", options=q8.options)

    blocks = [presence, counts, identity, details, spatial, props_block, actions,
              capability, motion, within, across, extra]
    return [b for b in blocks if b.items]


def iter_items(blocks: List[BlockBuilder]) -> List[ScheduleItem]:
    return [item for b in blocks for item in b.items]


def checklist_nothing_wrong_number(item: ScheduleItem) -> int:
    return len(item.checklist_options) + 1


def nothing_wrong_label() -> str:
    return NOTHING_WRONG
