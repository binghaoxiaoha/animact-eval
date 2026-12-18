"""Offline end-to-end demo (no API keys or third-party packages required).

Generates synthetic judge outputs for three toy model profiles across the eight
bundled demo stories (one per capability mode M1-M8), scores them with the
ANIMACT rubric, and writes a Markdown + JSON report to examples/demo_output/.

All numbers produced by this script are SYNTHETIC dry-run outputs, not real
video-generation model measurements.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animact_eval.judges.replay import synthesize_response  # noqa: E402
from animact_eval.report import write_report  # noqa: E402
from animact_eval.schema import ClipRecord, load_story_cards  # noqa: E402
from animact_eval.scoring import score_clip_response  # noqa: E402

PROFILES = {
    "synthetic-strong": 0.94,
    "synthetic-mid": 0.78,
    "synthetic-weak": 0.56,
}


def main() -> None:
    stories = load_story_cards(ROOT / "examples" / "stories.jsonl")
    recordings = {}
    scores = []
    for model_name, pass_p in PROFILES.items():
        for story in stories:
            clip = ClipRecord(story=story, model_name=model_name)
            raw = synthesize_response(clip, pass_probability=pass_p, seed=42)
            recordings[clip.uid] = json.loads(raw)
            scores.append(score_clip_response(story, model_name, raw, judge_name="synthetic-replay"))

    out_dir = ROOT / "examples" / "demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "examples" / "demo_recordings.json").write_text(
        json.dumps(recordings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for s in scores:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")

    report = write_report(scores, out_dir, n_resamples=500, seed=42)
    print(f"Synthetic demo complete: {out_dir / 'report.md'}")
    print(f"Clean-clip rate: {report['failures']['clean_clip_rate']:.3f}")


if __name__ == "__main__":
    main()
