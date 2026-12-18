"""Builds the AI-judge prompt following ANIMACT Appendix A.10."""

from __future__ import annotations

from typing import List

from .schedule import BlockBuilder, build_schedule, iter_items
from .schema import StoryCard
from .taxonomy import PROBE_MODES

GRADING_INSTRUCTIONS = """You are grading one short generated video clip, exactly as a trained human reviewer would.

GRADING INSTRUCTIONS
The clip was generated from a short written story and a set of reference images.
Record WHAT ACTUALLY APPEARS AND HAPPENS IN THE VIDEO, not what the story intended.

Do not grade visual attractiveness or polish. A visually appealing clip can still be incorrect, and a rough-looking clip can still satisfy the story.

Judge only visible evidence:
- Never give credit because the story says something should happen.
- If it cannot be seen, treat it as not having happened.
- If an unintended error is visible, count it even if the story does not mention it.

Response options:
Yes = clearly true throughout the relevant evidence.
Partial = only partly true, inconsistent, or visually ambiguous.
No = clearly not true.
If a question provides only Yes/No, choose only from those options.
For checklist questions, select every applicable failure. If nothing is wrong, select only the designated "Nothing wrong" option. Never return an empty checklist.

Important distinctions:
1. Action occurrence vs. visibility
"did_it_happen" asks whether the intended event occurs.
"could_you_see_it" asks whether the event is sufficiently visible and unobstructed to verify.
If the action did not happen (did_it_happen = 2), return null for could_you_see_it.
2. Within-shot glitches vs. invented content
Popping, vanishing, or swapping refers to an expected entity flickering, disappearing, reappearing, or morphing unexpectedly within a shot.
Invented content refers to a new action, object, or event not requested by the story.
3. Intended state changes
Do not penalize an appearance or object-state change explicitly required by the story.
4. Shot boundaries
A cut is a transition to a new shot. Questions about continuity across cuts are distinct from within-shot stability questions."""

OUTPUT_FORMAT = """OUTPUT FORMAT
Return ONLY one JSON object. Do not include commentary outside the JSON.
Every option in the instantiated question schedule is numbered.
Return the NUMBER of the selected option rather than repeating its text.
Provide one short rationale (maximum 25 words) for every scored entry, stating the visible evidence that determined the answer.

Entry formats:
- Single-choice item:
  {"block": "<id>", "item": <n>, "choice": <option_number>, "rationale": "<=25 words"}
- Multi-select checklist item:
  {"block": "<id>", "item": <n>, "choices": [<option_numbers>], "rationale": "<=25 words"}
- Per-object item (cast_presence, cast_count, fine_details, prop_steady, capability when an [object] is shown):
  {"block": "<id>", "item": <n>, "object": "<exact [object] string>", "choice": <option_number> OR "choices": [<option_numbers>], "rationale": "<=25 words"}
- Action item (block "actions"):
  {"block": "actions", "item": <n>, "did_it_happen": <1_or_2>, "could_you_see_it": <1_2_3_or_null>, "rationale": "<=25 words"}
- Free-text item:
  {"block": "<id>", "item": <n>, "text": "<text or 'none'>"}

Wrap all entries as:
{"answers": [ ... ]}"""


def _format_block(block: BlockBuilder) -> str:
    if not block.items:
        return "(not applicable to this story)"
    return "\n".join(item.format_for_prompt() for item in block.items)


def build_judge_prompt(story: StoryCard, blocks: List[BlockBuilder] | None = None) -> str:
    blocks = blocks or build_schedule(story)
    by_name = {b.name: b for b in blocks}
    total = len(iter_items(blocks))

    char_lines = [
        f"{i}. {c.id}: {c.visible_description}" + (f" (reference image: {c.reference_image})" if c.reference_image else "")
        for i, c in enumerate(story.cast, 1)
    ]
    prop_lines = [
        f"{i}. {p.id}: {p.visible_description}" + (f" (reference image: {p.reference_image})" if p.reference_image else "")
        for i, p in enumerate(story.props, 1)
    ]
    refs = "\n".join(char_lines + (["Props:"] + prop_lines if prop_lines else []))
    mode = PROBE_MODES[story.major_mode]

    parts = [
        GRADING_INSTRUCTIONS,
        "STORY\n" + story.story_prompt + (f"\nSetting: {story.setting}" if story.setting else ""),
        "REFERENCE CHARACTERS\nThe reference images are attached alongside this prompt in cast-then-prop order.\n" + refs,
        "[CAST AND ENTITY PRESENCE]\n" + _format_block(by_name.get("cast_presence", BlockBuilder("x")))
        + "\n\n[CAST COUNT]\n" + _format_block(by_name.get("cast_count", BlockBuilder("x"))),
        "[IDENTITY AND APPEARANCE]\n" + _format_block(by_name.get("appearance", BlockBuilder("x")))
        + "\n\n[MUST-NOT-CHANGE DETAILS]\n" + _format_block(by_name.get("fine_details", BlockBuilder("x"))),
        "[BACKGROUND AND SPATIAL CONSISTENCY]\n" + _format_block(by_name.get("spatial", BlockBuilder("x"))),
        "[PROP STABILITY -- if applicable]\n" + _format_block(by_name.get("prop_steady", BlockBuilder("x"))),
        "[STORY ACTIONS]\n" + _format_block(by_name.get("actions", BlockBuilder("x"))),
        f"[TARGET CAPABILITY]\nThis story probes {mode.code}: {mode.name}. {mode.description}\n"
        + _format_block(by_name.get("capability", BlockBuilder("x"))),
        "[MOTION AND PHYSICAL BEHAVIOR]\n" + _format_block(by_name.get("motion_physics", BlockBuilder("x"))),
        "[WITHIN-SHOT POPPING / VANISHING / SWAPPING]\n" + _format_block(by_name.get("within_shot", BlockBuilder("x"))),
        "[CONTINUITY ACROSS CUTS]\n" + _format_block(by_name.get("across_cut", BlockBuilder("x"))),
        "[UNREQUESTED CONTENT]\n" + _format_block(by_name.get("extra_content", BlockBuilder("x"))),
        OUTPUT_FORMAT + f"\nReturn exactly {total} entries, one for every instantiated evaluation item.",
    ]
    return "\n\n========================\n\n".join(parts)
