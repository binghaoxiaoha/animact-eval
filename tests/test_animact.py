from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from animact_eval.aggregate import axis_scores, clip_score, failed_axes, summarize_models
from animact_eval.judges import ReplayJudge, majority_vote_responses, synthesize_response
from animact_eval.prompting import build_judge_prompt
from animact_eval.schedule import build_schedule, iter_items
from animact_eval.schema import ClipRecord, StoryCard, load_story_cards
from animact_eval.scoring import ClipScore, parse_judge_json, score_clip_response
from animact_eval.stats import (
    holm_adjust,
    judge_human_agreement,
    pairwise_model_tests,
    partial_spearman,
    question_centered_spearman,
    spearman,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "stories.jsonl"


def load_story(task_id: str) -> StoryCard:
    return {s.task_id: s for s in load_story_cards(EXAMPLES)}[task_id]


class TestSchemaAndSchedule(unittest.TestCase):
    def test_all_eight_modes_validate(self):
        stories = load_story_cards(EXAMPLES)
        self.assertEqual(len(stories), 8)
        self.assertEqual({s.major_mode for s in stories}, {f"M{i}" for i in range(1, 9)})
        for s in stories:
            self.assertTrue(1 <= s.reference_load <= 4)
            items = iter_items(build_schedule(s))
            self.assertGreater(len(items), 15)

    def test_m3_instantiates_per_edge_and_conditional_direction(self):
        story = load_story("demo_m3_market")
        items = iter_items(build_schedule(story))
        m31 = [i for i in items if i.code == "M3.1"]
        m32 = [i for i in items if i.code == "M3.2"]
        self.assertEqual(len(m31), 3)
        self.assertEqual(len(m32), 3)
        self.assertTrue(all(i.conditional_on_code == "M3.1" for i in m32))
        self.assertTrue(all(not i.contributes_to_score for i in m32))

    def test_prompt_includes_appendix_sections_and_hides_nothing_from_judge(self):
        story = load_story("demo_m6_twins")
        prompt = build_judge_prompt(story)
        for section in ("GRADING INSTRUCTIONS", "REFERENCE CHARACTERS", "TARGET CAPABILITY", "OUTPUT FORMAT"):
            self.assertIn(section, prompt)
        self.assertIn("bright red knitted scarf", prompt)
        self.assertIn('"answers"', prompt)

    def test_invalid_reference_load_rejected(self):
        raw = {"task_id": "bad", "story_prompt": "x", "major_mode": "M1", "cast": []}
        with self.assertRaises(ValueError):
            StoryCard.from_dict(raw)


class TestScoring(unittest.TestCase):
    def test_perfect_response_is_clean_pass(self):
        story = load_story("demo_m3_market")
        clip = ClipRecord(story=story, model_name="toy-perfect")
        raw = synthesize_response(clip, pass_probability=1.0, seed=1)
        scored = score_clip_response(story, "toy-perfect", raw)
        self.assertEqual(scored.warnings, [])
        self.assertAlmostEqual(clip_score(scored, "item"), 1.0)
        self.assertAlmostEqual(clip_score(scored, "axis"), 1.0)
        self.assertEqual(failed_axes(scored)[0], 0)

    def test_polarity_and_conditional_action_staging(self):
        story = load_story("demo_m1_cartwheel")
        clip = ClipRecord(story=story, model_name="toy")
        payload = json.loads(synthesize_response(clip, pass_probability=1.0))
        for ans in payload["answers"]:
            if ans["block"] == "spatial" and ans["item"] == 1:
                ans["choice"] = 1  # OR5 inverted: Yes = background changed => 0.0
            if ans["block"] == "appearance":
                ans["choices"] = [3]  # OR3 part-missing-appears failure
            if ans["block"] == "actions" and ans["item"] == 1:
                ans["did_it_happen"] = 2
                ans["could_you_see_it"] = None
            if ans["block"] == "actions" and ans["item"] == 2:
                ans["did_it_happen"] = 1
                ans["could_you_see_it"] = 2  # Partial => 0.5
        scored = score_clip_response(story, "toy", payload)
        per_axis = axis_scores(scored)
        self.assertEqual(per_axis["OR5"], 0.0)
        self.assertAlmostEqual(per_axis["OR3"], 0.8)
        self.assertEqual(per_axis["OR9"], 0.75)
        self.assertAlmostEqual(per_axis["OR13"], (0.5 + 1.0 + 1.0) / 3.0)  # only the 3 occurred actions count in OR13
        _, failed = failed_axes(scored)
        self.assertIn("OR5", failed)
        self.assertIn("OR13", failed)
        self.assertIn("OR9", failed)  # beat 1 has a single action and it did not happen

    def test_or9_beat_level_clean_pass_rule(self):
        story = load_story("demo_m3_market")
        clip = ClipRecord(story=story, model_name="toy")
        payload = json.loads(synthesize_response(clip, pass_probability=1.0))
        # Miss beat 1 (braiding) while keeping beats 2-4: OR9 must fail.
        for ans in payload["answers"]:
            if ans["block"] == "actions" and ans["item"] == 1:
                ans["did_it_happen"] = 2
                ans["could_you_see_it"] = None
        scored = score_clip_response(story, "toy", payload)
        self.assertAlmostEqual(axis_scores(scored)["OR9"], 0.75)
        self.assertIn("OR9", failed_axes(scored)[1])

    def test_or10_extra_text_merges_into_derived_binary(self):
        story = load_story("demo_m2_telescope")
        clip = ClipRecord(story=story, model_name="toy")
        payload = json.loads(synthesize_response(clip, pass_probability=1.0))
        for ans in payload["answers"]:
            if ans["block"] == "extra_content" and ans["item"] == 2:
                ans["text"] = "navigator's kerchief turns green"
        scored = score_clip_response(story, "toy", payload)
        extras = [i for i in scored.items if i.code == "OR10.extra-changed-or-missing"]
        self.assertEqual(len(extras), 1)
        self.assertEqual(extras[0].score, 0.0)

    def test_parse_json_with_markdown_fence(self):
        parsed = parse_judge_json('Here is the result:\n```json\n{"answers": [{"block": "a", "item": 1}]}\n```')
        self.assertEqual(len(parsed["answers"]), 1)


class TestStatsAndEnsemble(unittest.TestCase):
    def test_spearman_and_partial_spearman(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        self.assertAlmostEqual(spearman(x, y), 1.0)
        z = [2.0, 3.0, 5.0, 11.0, 7.0]
        self.assertAlmostEqual(partial_spearman(x, x, z), 1.0)
        noisy = [1.2, 1.9, 3.2, 3.8, 5.4]
        self.assertGreater(partial_spearman(x, noisy, z), 0.9)

    def test_question_centered_spearman_removes_question_difficulty(self):
        qs = ["q_easy"] * 3 + ["q_hard"] * 3
        human = [0.8, 0.9, 1.0, 0.2, 0.3, 0.4]
        judge = [0.75, 0.85, 0.95, 0.1, 0.2, 0.3]
        self.assertAlmostEqual(question_centered_spearman(human, judge, qs), 1.0)

    def test_holm_adjustment_is_monotone(self):
        raw = {("a", "b"): 0.001, ("a", "c"): 0.02, ("b", "c"): 0.2}
        adj = holm_adjust(raw)
        self.assertAlmostEqual(adj[("a", "b")], 0.003)
        self.assertAlmostEqual(adj[("a", "c")], 0.04)
        self.assertAlmostEqual(adj[("b", "c")], 0.2)

    def test_pairwise_separation_and_agreement(self):
        stories = load_story_cards(EXAMPLES)
        scores = []
        for model, p in (("strong", 0.95), ("weak", 0.55)):
            for s in stories:
                clip = ClipRecord(story=s, model_name=model)
                raw = synthesize_response(clip, pass_probability=p, seed=7)
                scores.append(score_clip_response(s, model, raw))
        res = pairwise_model_tests(scores, n_resamples=200, seed=42)
        self.assertEqual(res["models"], ["strong", "weak"])
        self.assertEqual(len(res["adjacent"]), 1)
        self.assertEqual(res["adjacent"][0]["verdict"], "separated")

        agree = judge_human_agreement(scores, scores)
        self.assertAlmostEqual(agree["model_ranking_spearman"], 1.0)
        self.assertAlmostEqual(agree["question_centered_spearman_model_level"], 1.0)

    def test_majority_vote(self):
        story = load_story("demo_m2_telescope")
        clip = ClipRecord(story=story, model_name="m")
        r1 = synthesize_response(clip, pass_probability=1.0, seed=1)
        r2 = synthesize_response(clip, pass_probability=1.0, seed=2)
        r3 = synthesize_response(clip, pass_probability=0.5, seed=3)
        merged = majority_vote_responses([r1, r2, r3])
        scored = score_clip_response(story, "m", merged)
        self.assertAlmostEqual(clip_score(scored, "item"), 1.0)


if __name__ == "__main__":
    unittest.main()
