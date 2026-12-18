from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_MODES = tuple(f"M{i}" for i in range(1, 9))
DEFAULT_STYLE = "Generate a stylized 3D CGI animated-film video"


@dataclass(frozen=True)
class EntityRef:
    id: str
    visible_description: str
    reference_image: Optional[str] = None
    must_not_change: tuple[str, ...] = ()
    held_by: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EntityRef":
        if not data.get("id") or not data.get("visible_description"):
            raise ValueError(f"Entity requires 'id' and 'visible_description': {data!r}")
        return cls(
            id=str(data["id"]),
            visible_description=str(data["visible_description"]),
            reference_image=data.get("reference_image"),
            must_not_change=tuple(str(x) for x in data.get("must_not_change", [])),
            held_by=data.get("held_by"),
        )


@dataclass(frozen=True)
class KeyAction:
    description: str
    beat: int = 1
    actor: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Any, default_beat: int = 1) -> "KeyAction":
        if isinstance(data, str):
            return cls(description=data, beat=default_beat)
        if not data.get("description"):
            raise ValueError(f"Key action requires 'description': {data!r}")
        return cls(
            description=str(data["description"]),
            beat=int(data.get("beat", default_beat)),
            actor=data.get("actor"),
        )


@dataclass(frozen=True)
class InteractionEdge:
    source: str
    target: str
    action: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InteractionEdge":
        missing = {"source", "target", "action"} - set(data)
        if missing:
            raise ValueError(f"Interaction edge missing {sorted(missing)}: {data!r}")
        return cls(source=str(data["source"]), target=str(data["target"]), action=str(data["action"]))


@dataclass(frozen=True)
class StoryCard:
    task_id: str
    story_prompt: str
    major_mode: str
    cast: tuple[EntityRef, ...]
    props: tuple[EntityRef, ...] = ()
    key_actions: tuple[KeyAction, ...] = ()
    interaction_graph: tuple[InteractionEdge, ...] = ()
    target_character_id: Optional[str] = None
    secondary_character_ids: tuple[str, ...] = ()
    partner_character_id: Optional[str] = None
    setting: str = ""
    style: str = DEFAULT_STYLE
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def reference_load(self) -> int:
        return len(self.cast) + len(self.props)

    def entity_map(self) -> Dict[str, EntityRef]:
        return {e.id: e for e in (*self.cast, *self.props)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StoryCard":
        for req in ("task_id", "story_prompt", "cast"):
            if req not in data:
                raise ValueError(f"Story card missing required field {req!r}")
        modes = data.get("modes") or {}
        major_mode = data.get("major_mode") or modes.get("major")
        if major_mode not in VALID_MODES:
            raise ValueError(f"Story {data.get('task_id')!r}: major_mode must be one of {VALID_MODES}, got {major_mode!r}")
        cast = tuple(EntityRef.from_dict(c) for c in data["cast"])
        props = tuple(EntityRef.from_dict(p) for p in data.get("props", []))
        if not (1 <= len(cast) + len(props) <= 4):
            raise ValueError(
                f"Story {data['task_id']!r}: reference load must be 1-4 (got {len(cast) + len(props)})"
            )
        raw_actions = data.get("key_actions", [])
        actions = tuple(
            KeyAction.from_dict(a, default_beat=min(i + 1, 4)) for i, a in enumerate(raw_actions)
        )
        edges = tuple(InteractionEdge.from_dict(e) for e in data.get("interaction_graph", []))
        known = {"task_id", "story_prompt", "major_mode", "modes", "cast", "props", "key_actions",
                 "interaction_graph", "target_character_id", "secondary_character_ids",
                 "partner_character_id", "setting", "style"}
        card = cls(
            task_id=str(data["task_id"]),
            story_prompt=str(data["story_prompt"]),
            major_mode=str(major_mode),
            cast=cast,
            props=props,
            key_actions=actions,
            interaction_graph=edges,
            target_character_id=data.get("target_character_id"),
            secondary_character_ids=tuple(str(x) for x in data.get("secondary_character_ids", [])),
            partner_character_id=data.get("partner_character_id"),
            setting=str(data.get("setting", "")),
            style=str(data.get("style") or DEFAULT_STYLE),
            extra_metadata={k: v for k, v in data.items() if k not in known},
        )
        card.validate_semantics()
        return card

    def validate_semantics(self) -> None:
        ids = [e.id for e in (*self.cast, *self.props)]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Story {self.task_id!r}: duplicate entity ids {ids}")
        if self.major_mode == "M3" and not self.interaction_graph:
            raise ValueError(f"Story {self.task_id!r}: M3 (Interaction) requires a non-empty interaction_graph")
        if self.target_character_id and self.target_character_id not in ids:
            raise ValueError(f"Story {self.task_id!r}: unknown target_character_id {self.target_character_id!r}")
        if self.major_mode in ("M5", "M6") and len(self.cast) < 2:
            raise ValueError(f"Story {self.task_id!r}: {self.major_mode} requires at least two cast members")
        if not self.target_character_id:
            object.__setattr__(self, "target_character_id", self.cast[0].id)
        if not self.secondary_character_ids:
            object.__setattr__(
                self, "secondary_character_ids", tuple(c.id for c in self.cast[1:])
            )


def load_story_cards(path: str | Path) -> List[StoryCard]:
    p = Path(path)
    cards: List[StoryCard] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {e}") from e
            card = StoryCard.from_dict(raw)
            cards.append(card)
    return cards


@dataclass(frozen=True)
class ClipRecord:
    story: StoryCard
    model_name: str
    video_path: Optional[str] = None
    frames_dir: Optional[str] = None
    clip_id: str = ""

    @property
    def uid(self) -> str:
        return self.clip_id or f"{self.story.task_id}::{self.model_name}"
