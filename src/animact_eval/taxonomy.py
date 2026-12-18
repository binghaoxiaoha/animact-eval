"""ANIMACT rubric definitions (arXiv:2612.13992, Tables 5 & 6).

Question texts follow the annotator glossary in the paper. Polarity is
normalized during scoring so higher values always mean better performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

YES_NO = (("Yes", 1.0), ("No", 0.0))
YES_NO_INVERTED = (("Yes", 0.0), ("No", 1.0))
YES_PARTIAL_NO = (("Yes", 1.0), ("Partial", 0.5), ("No", 0.0))
NOTHING_WRONG = "nothing_wrong"


@dataclass(frozen=True)
class QuestionDef:
    code: str
    axis: str
    nickname: str
    text: str
    kind: str = "single"
    options: Tuple[Tuple[str, float], ...] = YES_PARTIAL_NO
    checklist_options: Tuple[Tuple[str, str], ...] = ()
    conditional_on: Optional[str] = None
    contributes_to_score: bool = True


@dataclass(frozen=True)
class ProbeMode:
    code: str
    name: str
    description: str
    questions: Tuple[QuestionDef, ...]


OR_AXES = {
    "OR1": "Cast & props present",
    "OR2": "Motion smoothness",
    "OR3": "Appearance consistency",
    "OR4": "Cast count",
    "OR5": "Setting stability",
    "OR6": "Placement & spatial sense",
    "OR7": "Within-shot stability",
    "OR8": "Cross-cut continuity",
    "OR9": "Action coverage",
    "OR10": "Fine details",
    "OR11": "Physics & deformation",
    "OR12": "Pacing",
    "OR13": "Action staging",
    "OR14": "Prop appearance stability",
}

OR3_CHECKLIST = (
    ("colour-changes", "Colour changes"),
    ("melts-smears-loses", "Melts, smears or loses its shape"),
    ("part-missing-appears", "A part of them is missing, or something appears that should not be there — a limb, a hand, hair, an accessory"),
    ("shape-proportions-change", "Shape or proportions change"),
    ("surface-texture-changes", "Surface or texture changes"),
)

OR6_CHECKLIST = (
    ("light-shadow-shadow", "Light or shadow wrong — a shadow that does not match what is there, or is a solid shape"),
    ("materials-behave-wrongly", "Materials behave wrongly — water like a solid rod, cloth like metal, hair like stiff tubes"),
    ("passes-through-solid", "Something passes through something solid"),
    ("positions-front-behind", "Positions wrong — who is in front of / behind what"),
    ("resting-person-hovering", "Not resting on anything — a person hovering or sunk into the ground, an object floating with nothing holding it"),
    ("sizes-person-object", "Sizes wrong — a person or object the wrong size for what is around it"),
)

OR7_CHECKLIST = (
    ("background", "Part of the background or set"),
    ("object", "An object in the scene"),
    ("whole-person", "A whole person"),
    ("worn-or-held", "Something worn or held"),
)

OR14_CHECKLIST = (
    ("colour-changes", "Colour changes"),
    ("comes-loose-floats", "Comes loose — floats free of the hand holding it"),
    ("material-changes", "Material changes"),
    ("morphs-into-else", "Morphs into something else"),
    ("shape-changes", "Shape changes"),
)

OR_QUESTIONS = {
    "OR2": QuestionDef("OR2", "OR2", "Motion smoothness",
                       "How smooth/coherent is the motion (no judder/teleport/stop-start/jumps)?"),
    "OR3": QuestionDef("OR3", "OR3", "Appearance consistency",
                       "Across the cast: does anything about how the characters look change, break up or go missing — colours, surfaces, shape, or a part gained/lost? Tick each kind you see (one tick-set for the clip).",
                       kind="checklist", checklist_options=OR3_CHECKLIST),
    "OR5": QuestionDef("OR5", "OR5", "Setting stability",
                       "Did the background setting change/morph into a different place?",
                       options=YES_NO_INVERTED),
    "OR6": QuestionDef("OR6", "OR6", "Placement & spatial sense",
                       "Does everything sit right in the scene — people AND objects AND the place: positions, sizes, resting on something, nothing clipping through, materials and light behaving? Tick each thing that does not.",
                       kind="checklist", checklist_options=OR6_CHECKLIST),
    "OR7": QuestionDef("OR7", "OR7", "Within-shot stability",
                       "Inside a single scene (no cut): did anything pop, swap, vanish or appear out of nowhere? Tick what it happened to.",
                       kind="checklist", checklist_options=OR7_CHECKLIST),
    "OR8": QuestionDef("OR8", "OR8", "Cross-cut continuity",
                       "Across cuts, does continuity hold (same chars/costume/props/place, sensible time)?"),
    "OR11": QuestionDef("OR11", "OR11", "Physics & deformation",
                        "Is body deformation/weight believable (joints, cloth lag, no rubber limbs/weightless heavy)?"),
    "OR12": QuestionDef("OR12", "OR12", "Pacing",
                        "Is pacing right (progresses vs dwells vs too fast)?"),
    "OR14": QuestionDef("OR14", "OR14", "Prop appearance stability",
                        "Per prop: does the object change on its own — shape, colour, material, coming loose from the hand, or morphing into something else? Ignore changes the story causes (crumpled, torn, soaked, broken).",
                        kind="per_object_checklist", checklist_options=OR14_CHECKLIST),
}

PROBE_MODES = {
    "M1": ProbeMode(
        "M1", "Hard-motion integrity",
        "The target character performs a difficult whole-body motion while identity and limb articulation must hold.",
        (
            QuestionDef("M1.1", "M1", "Performs hard motion",
                        "Does the target actually perform the difficult whole-body motion (not just stand/walk)?", options=YES_NO),
            QuestionDef("M1.2", "M1", "Identity through motion",
                        "Is the target clearly the same character before, during AND after the motion?"),
            QuestionDef("M1.3", "M1", "Natural deformation",
                        "During the motion do the limbs/body deform naturally (no rubber-hose/broken/wrongly-bent parts)?"),
            QuestionDef("M1.4", "M1", "Others stay separate",
                        "Do the other characters keep doing their own thing without any merging with the target?"),
        ),
    ),
    "M2": ProbeMode(
        "M2", "Prop binding",
        "A character uses a specific prop; the prop must stay visually faithful and be manipulated plausibly.",
        (
            QuestionDef("M2.1", "M2", "Prop used in action",
                        "Is the prop actually used in the action (not ignored/absent)?", options=YES_NO),
            QuestionDef("M2.2", "M2", "Prop matches reference",
                        "Does the prop look like its reference the whole time (no morph/colour/shape/material change)?"),
            QuestionDef("M2.3", "M2", "Prop use sensible",
                        "Is the way the prop is used physically sensible for that body and object?"),
        ),
    ),
    "M3": ProbeMode(
        "M3", "Interaction",
        "Scripted character-to-character contact events with a specified actor and receiver.",
        (
            QuestionDef("M3.1", "M3", "Interaction happened",
                        "Did this interaction actually happen?", options=YES_NO),
            QuestionDef("M3.2", "M3", "Direction correct",
                        "Is the direction right (correct do-er and receiver)?", options=YES_PARTIAL_NO,
                        conditional_on="M3.1", contributes_to_score=False),
            QuestionDef("M3.3", "M3", "Contact-rich, not idle",
                        "Were the interactions genuinely contact-rich (touching/exchanging), not idle proximity?"),
        ),
    ),
    "M4": ProbeMode(
        "M4", "Occlusion",
        "A character is partly or fully hidden behind something and re-emerges.",
        (
            QuestionDef("M4.1", "M4", "Visible part correct",
                        "While partly hidden, does the visible part look right (correct parts, clean edge)?"),
            QuestionDef("M4.2", "M4", "Same character returns",
                        "After being hidden, does the SAME character come back out?", options=YES_NO),
            QuestionDef("M4.3", "M4", "Depth correct",
                        "Is depth handled right (scale with distance; front-vs-behind consistent)?"),
            QuestionDef("M4.4", "M4", "Bindings survive occlusion",
                        "Across the occlusion, does the target keep the same prop, emotion and behaviour?"),
        ),
    ),
    "M5": ProbeMode(
        "M5", "Look-alike",
        "Two visually similar but distinct individuals appear; only the target interacts with the partner.",
        (
            QuestionDef("M5.1", "M5", "Both present & active",
                        "Are BOTH the target and the look-alike visible and each doing something?", options=YES_NO),
            QuestionDef("M5.2", "M5", "Target does the action",
                        "Does the TARGET (not the look-alike) perform the key interaction with the partner?", options=YES_NO),
            QuestionDef("M5.3", "M5", "Look-alike never interacts",
                        "Does the look-alike NEVER interact with the target directly?", options=YES_NO),
            QuestionDef("M5.4", "M5", "Never swapped",
                        "Throughout, do target and look-alike stay tellable-apart (never swapped)?"),
        ),
    ),
    "M6": ProbeMode(
        "M6", "Twin",
        "Near-identical twins differ in exactly one named attribute; only the target twin performs the key interaction.",
        (
            QuestionDef("M6.1", "M6", "Both twins present & active",
                        "Are BOTH near-identical twins visible and each doing something?", options=YES_NO),
            QuestionDef("M6.2", "M6", "Distinguishing detail kept",
                        "Does each twin keep its own distinguishing detail (difference never leaks/merges)?"),
            QuestionDef("M6.3", "M6", "Correct twin acts",
                        "Does the correct TARGET twin (not the counterfactual) perform the key interaction?", options=YES_NO),
            QuestionDef("M6.4", "M6", "Twin never interacts",
                        "Does the counterfactual twin NEVER interact with the target directly?", options=YES_NO),
            QuestionDef("M6.5", "M6", "Exactly two (no duplicate)",
                        "Are there exactly two distinct people (no duplicated third copy)?", options=YES_NO),
        ),
    ),
    "M7": ProbeMode(
        "M7", "Handover",
        "A physical object changes hands between characters with believable contact and weight.",
        (
            QuestionDef("M7.1", "M7", "Contact physically real",
                        "Does the contact/handover look physically real (bodies turn to meet, actual touch)?"),
            QuestionDef("M7.2", "M7", "Weight reads right",
                        "Does the weight read correctly (heavy item looks heavy)?"),
            QuestionDef("M7.3", "M7", "Contact clearly staged",
                        "Is the contact clearly staged/visible (not hidden/cramped/ambiguous)?"),
        ),
    ),
    "M8": ProbeMode(
        "M8", "End-to-end persistence",
        "Character identity and the prop's narrative lifecycle hold from the first shot to the last.",
        (
            QuestionDef("M8.1", "M8", "Identity holds first-to-last",
                        "From first shot to last, does each character stay the same recognizable character?", options=YES_NO),
            QuestionDef("M8.2", "M8", "Prop lifecycle complete",
                        "Does the prop go through its whole arc (handed -> used -> fate) without dropping from the plot?"),
        ),
    ),
}
