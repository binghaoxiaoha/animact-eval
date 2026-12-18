from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .aggregate import clip_score, failed_axes
from .judges import EnsembleJudge, GeminiJudge, OpenAICompatibleJudge, ReplayJudge
from .prompting import build_judge_prompt
from .report import write_report
from .schedule import build_schedule, iter_items
from .schema import ClipRecord, load_story_cards
from .scoring import ClipScore, parse_judge_json, score_clip_response
from .stats import judge_human_agreement


def _read_jsonl(path: str | Path) -> List[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: str | Path, rows: List[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_clips(stories_path: str, clips_path: Optional[str], videos_root: Optional[str]) -> List[ClipRecord]:
    stories = {s.task_id: s for s in load_story_cards(stories_path)}
    clips: List[ClipRecord] = []
    if clips_path:
        for row in _read_jsonl(clips_path):
            tid = row["task_id"]
            if tid not in stories:
                raise ValueError(f"Clip references unknown task_id {tid!r}")
            clips.append(ClipRecord(
                story=stories[tid],
                model_name=row["model_name"],
                video_path=row.get("video_path"),
                frames_dir=row.get("frames_dir"),
                clip_id=row.get("clip_id", ""),
            ))
    elif videos_root:
        root = Path(videos_root)
        for mp4 in sorted(root.glob("*/*.mp4")):
            tid = mp4.stem
            if tid in stories:
                clips.append(ClipRecord(story=stories[tid], model_name=mp4.parent.name, video_path=str(mp4)))
    else:
        for story in stories.values():
            clips.append(ClipRecord(story=story, model_name="default"))
    if not clips:
        raise ValueError("No clips found to evaluate")
    return clips


def _build_judge(args):
    backend = args.judge
    if backend == "replay":
        return ReplayJudge(recordings_path=getattr(args, "recordings", None), pass_probability=args.pass_probability)
    if backend == "openai":
        return OpenAICompatibleJudge(model=args.judge_model, base_url=args.base_url)
    if backend == "gemini":
        return GeminiJudge(model=args.judge_model)
    if backend == "ensemble":
        specs = [s.strip() for s in args.judge_model.split(",") if s.strip()]
        judges = []
        for spec in specs:
            provider, _, mname = spec.partition(":")
            if provider == "gemini":
                judges.append(GeminiJudge(model=mname))
            else:
                judges.append(OpenAICompatibleJudge(model=mname or provider))
        return EnsembleJudge(judges)
    raise ValueError(f"Unknown judge backend {backend!r}")


def cmd_validate(args) -> int:
    stories = load_story_cards(args.stories)
    for s in stories:
        items = iter_items(build_schedule(s))
        print(f"[OK] {s.task_id}: mode={s.major_mode}, refs={s.reference_load}, actions={len(s.key_actions)}, instantiated_items={len(items)}")
    print(f"Validated {len(stories)} story cards.")
    return 0


def cmd_prompt(args) -> int:
    stories = load_story_cards(args.stories)
    for s in stories:
        if args.task_id and s.task_id != args.task_id:
            continue
        print(build_judge_prompt(s))
        if args.task_id:
            break
    return 0


def cmd_run(args) -> int:
    judge = _build_judge(args)
    clips = _load_clips(args.stories, args.clips, args.videos_root)
    rows = []
    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    if raw_dir:
        raw_dir.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        prompt = build_judge_prompt(clip.story)
        raw = judge.judge_clip(clip, prompt, max_frames=args.max_frames)
        if raw_dir:
            safe = clip.uid.replace("/", "_").replace(":", "_")
            (raw_dir / f"{safe}.json").write_text(raw, encoding="utf-8")
        try:
            scored = score_clip_response(clip.story, clip.model_name, raw, judge_name=judge.name)
        except (ValueError, KeyError) as e:
            print(f"[WARN] Failed to parse judge output for {clip.uid}: {e}", file=sys.stderr)
            continue
        rows.append(scored.to_dict())
        s_item = clip_score(scored, "item")
        n_fail, _ = failed_axes(scored)
        print(f"[SCORED] {clip.uid}: item_score={s_item:.3f}, failed_axes={n_fail}, warnings={len(scored.warnings)}")

    _write_jsonl(args.output, rows)
    print(f"Saved {len(rows)} clip scores to {args.output}")
    return 0


def cmd_score(args) -> int:
    stories = {s.task_id: s for s in load_story_cards(args.stories)}
    rows = []
    for entry in _read_jsonl(args.raw_responses):
        tid = entry["task_id"]
        story = stories[tid]
        raw = entry.get("response")
        if isinstance(raw, str) and Path(raw).is_file():
            raw = Path(raw).read_text(encoding="utf-8")
        payload = parse_judge_json(raw) if isinstance(raw, str) else raw
        scored = score_clip_response(story, entry["model_name"], payload, judge_name=args.judge_name)
        rows.append(scored.to_dict())
    _write_jsonl(args.output, rows)
    print(f"Scored {len(rows)} responses -> {args.output}")
    return 0


def cmd_report(args) -> int:
    clips = [ClipScore.from_dict(r) for r in _read_jsonl(args.scores)]
    report = write_report(clips, args.output_dir, n_resamples=args.n_resamples, seed=args.seed)
    md = Path(args.output_dir) / "report.md"
    print(f"Wrote {md} and report.json (clean-clip rate={report['failures']['clean_clip_rate']})")
    return 0


def cmd_agreement(args) -> int:
    human = [ClipScore.from_dict(r) for r in _read_jsonl(args.human)]
    judge = [ClipScore.from_dict(r) for r in _read_jsonl(args.judge)]
    metrics = judge_human_agreement(human, judge)
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="animact-eval", description="ANIMACT capability taxonomy & VLM judge reproduction")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate story cards and show instantiated item counts")
    p_val.add_argument("--stories", required=True)
    p_val.set_defaults(func=cmd_validate)

    p_prompt = sub.add_parser("prompt", help="Print the instantiated AI-judge prompt (Appendix A.10)")
    p_prompt.add_argument("--stories", required=True)
    p_prompt.add_argument("--task_id", default=None)
    p_prompt.set_defaults(func=cmd_prompt)

    p_run = sub.add_parser("run", help="Run a VLM judge over clips and write normalized item scores")
    p_run.add_argument("--stories", required=True)
    p_run.add_argument("--clips", default=None, help="JSONL with task_id, model_name, video_path / frames_dir")
    p_run.add_argument("--videos_root", default=None, help="Directory laid out as <model_name>/<task_id>.mp4")
    p_run.add_argument("--judge", choices=["replay", "openai", "gemini", "ensemble"], default="replay")
    p_run.add_argument("--judge_model", default="gpt-4o", help="Model id, or comma-separated provider:model list for ensemble")
    p_run.add_argument("--base_url", default=None, help="OpenAI-compatible base URL")
    p_run.add_argument("--recordings", default=None, help="Recorded judge JSON/JSONL for replay mode")
    p_run.add_argument("--pass_probability", type=float, default=0.8, help="Synthetic pass rate for replay dry runs")
    p_run.add_argument("--max_frames", type=int, default=16)
    p_run.add_argument("--raw_dir", default=None, help="Optional directory to store raw judge JSON responses")
    p_run.add_argument("--output", required=True)
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="Score pre-collected judge JSON responses offline")
    p_score.add_argument("--stories", required=True)
    p_score.add_argument("--raw_responses", required=True, help="JSONL with task_id, model_name, response")
    p_score.add_argument("--judge_name", default="offline")
    p_score.add_argument("--output", required=True)
    p_score.set_defaults(func=cmd_score)

    p_rep = sub.add_parser("report", help="Aggregate scores into Markdown + JSON leaderboard and analyses")
    p_rep.add_argument("--scores", required=True)
    p_rep.add_argument("--output_dir", required=True)
    p_rep.add_argument("--n_resamples", type=int, default=1000)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.set_defaults(func=cmd_report)

    p_agr = sub.add_parser("agreement", help="Compute Table 1 judge-vs-human (or judge-vs-judge) agreement")
    p_agr.add_argument("--human", required=True, help="Reference scores JSONL")
    p_agr.add_argument("--judge", required=True, help="Judge scores JSONL")
    p_agr.add_argument("--output", default=None)
    p_agr.set_defaults(func=cmd_agreement)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
