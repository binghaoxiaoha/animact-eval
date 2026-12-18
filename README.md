# animact-eval

[![CI](https://github.com/binghaoxiaoha/animact-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/binghaoxiaoha/animact-eval/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13992-b31b1b.svg)](https://arxiv.org/abs/2612.13992)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Unofficial reproduction of the **ANIMACT** capability taxonomy and VLM-judge evaluation protocol for multi-reference animated video generation ([arXiv:2612.13992](https://arxiv.org/abs/2612.13992), Dec 2026).

ANIMACT evaluates whether a reference-conditioned video model can execute a short multi-character story: preserving character identity, props, role assignments, contact interactions, and physical stability across shots. This repository implements the paper's **14 overall rubric axes (OR1–OR14)**, **8 targeted capability probes (M1–M8)**, **story-instantiated AI-judge prompt (Appendix A.10)**, and **statistical analysis pipeline**, with pluggable VLM judge backends.

> **Scope & disclaimer:** This is an independent, unofficial implementation. At the time of writing, the ANIMACT authors have not released their frozen 317-story asset bank or human annotations. Rubric definitions and prompt structure follow the paper's appendix; `examples/stories.jsonl` contains 8 original demo stories (one per capability mode) written for this repository, and `examples/demo_output/` contains **synthetic** dry-run results for pipeline verification.

## What is reproduced

| Component | Paper reference | Implementation |
| --- | --- | --- |
| Story-card schema (cast, props, key actions, interaction graph, must-not-change attributes) | Table 3, App. A.4 | `src/animact_eval/schema.py` |
| 14 overall criteria + 8 capability probes (41 rubric questions) | Tables 5 & 6, App. A.5 | `src/animact_eval/taxonomy.py` |
| Story-specific question expansion (~30–65 items per clip, conditional items) | App. A.5 | `src/animact_eval/schedule.py` |
| AI-judge prompt template (visible-evidence rules, numbered JSON options, <=25-word rationales) | App. A.10 | `src/animact_eval/prompting.py` |
| Polarity normalization, checklist decomposition, OR13 conditional on OR9, OR10 derived binary | Tables 6, App. A.10 | `src/animact_eval/scoring.py` |
| Item-weighted vs. axis-weighted scores; clean-pass / failed-axis analysis; reference-load profile | Sec. 3.1, 3.3, 3.4 | `src/animact_eval/aggregate.py` |
| Story-level bootstrap + Holm pairwise separation (partial order), partial Spearman controlling for prompt length, judge–human agreement (Spearman, question-centred $\rho_c$, concordance, minority recall/precision) | Table 1, Table 7, App. B | `src/animact_eval/stats.py` |

### Subtle protocol details handled explicitly

- **Two weighting schemes:** Section 3.1 weights every scored item equally, whereas Section 4 averages within axes first. The paper notes that this choice swaps the ranking of MiniMax-H3 and HappyHorse-1.1; both are reported side by side.
- **Clean-pass rule (Section 3.4):** An axis fails if any scored item is not a clean `Yes` (`Partial` counts as failure), except `OR9`, which passes when every story beat has at least half of its scripted actions marked `Yes`. In the paper, only 6.4% of clips pass all applicable axes despite high per-axis means.
- **Conditional denominators:** `OR13` (action staging) is scored only for actions where `OR9` occurred; `M3.2` (interaction direction) is queried per edge only when contact occurred (`M3.1`), and does not carry an independent axis score (matching Table 8).
- **Partial order rather than raw leaderboard:** Pairwise model differences are bootstrapped at the **story** level and corrected with **Holm's method** across all model pairs, reproducing Table 7's "separated / not separated" verdicts.
- **Judge calibration:** `animact-eval agreement` separates model-ranking correlation from clip/item-level agreement and minority-label recall, reflecting the paper's finding that VLM judges recover model rankings ($\rho \approx 0.886$) much better than individual human judgments.

## Installation

Requires Python 3.10+. The core engine, CLI, and offline demo have **zero third-party dependencies**.

```bash
git clone https://github.com/binghaoxiaoha/animact-eval.git
cd animact-eval
pip install -e .
```

## Quickstart (offline, no API key)

```bash
# Validate the 8 bundled story cards (M1-M8)
animact-eval validate --stories examples/stories.jsonl

# Inspect the instantiated Appendix A.10 prompt for a story
animact-eval prompt --stories examples/stories.jsonl --task_id demo_m3_market

# Run the synthetic end-to-end demo and generate examples/demo_output/report.md
python examples/make_demo_assets.py
python examples/run_offline_demo.py
```

## Evaluating your own generated videos

### 1. Prepare story cards and a clip manifest

Story cards are JSONL records separating generator-visible fields (`story_prompt`, `cast`, `props`) from evaluation-only metadata (`major_mode`, `key_actions`, `interaction_graph`, `must_not_change`). See `examples/stories.jsonl` for all eight capability modes (`M1`–`M8`).

Create a `clips.jsonl` manifest pointing to your model outputs (or place videos under `videos/<model_name>/<task_id>.mp4` and pass `--videos_root videos/`):

```json
{"task_id": "demo_m3_market", "model_name": "my-r2v-model", "video_path": "videos/my-r2v-model/demo_m3_market.mp4"}
{"task_id": "demo_m6_twins", "model_name": "my-r2v-model", "video_path": "videos/my-r2v-model/demo_m6_twins.mp4"}
```

### 2. Run a VLM judge

**OpenAI-compatible endpoint** (OpenAI GPT, Qwen-VL via DashScope, Moonshot/Kimi, vLLM, etc.). Video frames are sampled uniformly with `ffmpeg` when the endpoint accepts images rather than native video:

```bash
export OPENAI_API_KEY="sk-..."
# Optional: export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"

animact-eval run \
  --stories examples/stories.jsonl \
  --clips clips.jsonl \
  --judge openai \
  --judge_model qwen-vl-max \
  --raw_dir results/raw \
  --output results/scores.jsonl
```

**Google Gemini** (sends native MP4 video inline when under 18 MB, falling back to sampled frames):

```bash
export GEMINI_API_KEY="..."
animact-eval run \
  --stories examples/stories.jsonl \
  --clips clips.jsonl \
  --judge gemini \
  --judge_model gemini-2.5-pro \
  --output results/scores.jsonl
```

**Majority-of-3 ensemble** (matching Table 1):

```bash
animact-eval run \
  --stories examples/stories.jsonl \
  --clips clips.jsonl \
  --judge ensemble \
  --judge_model "gemini:gemini-2.5-pro,openai:qwen-vl-max,openai:gpt-4o" \
  --output results/ensemble_scores.jsonl
```

### 3. Generate the evaluation report

```bash
animact-eval report \
  --scores results/scores.jsonl \
  --output_dir results/report \
  --n_resamples 2000
```

Outputs `report.md` and `report.json` containing:
1. Model leaderboard (item-weighted and axis-weighted)
2. OR1–OR14 overall rubric profile
3. M1–M8 capability probe profile
4. Story-bootstrap + Holm pairwise separation verdicts
5. Failed-axis distribution and cumulative forgiveness curve
6. Reference-load vs. prompt-length partial Spearman correlations

### 4. Compare VLM judges against human labels

Score human annotations (using the same item JSON format) and run:

```bash
animact-eval agreement --human results/human_scores.jsonl --judge results/scores.jsonl
```

## Optional: combining with AnimeReward

ANIMACT measures factual, reference-grounded story execution; [AnimeReward](https://github.com/bilibili/Index-anisora/tree/main/reward) (from Index-AniSora) provides continuous perceptual dimensions (`visual_smooth`, `visual_motion`, `visual_quality`, `text-video_consist`, `character_consist`). The two are complementary: run AnimeReward's batch JSONL evaluator on the same clips and join on `task_id` / `video_path` when you need both perceptual quality and capability-level failure diagnosis.

## Running tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Citation

If you use this reproduction in your work, please cite the original ANIMACT paper:

```bibtex
@article{bhardwaj2026animact,
  title   = {ANIMACT: What Breaks When Characters Meet? A Capability Taxonomy for Multi-Reference Animated Video Generation},
  author  = {Bhardwaj, Shweta and Khedia, Ankit and Yalla, Rachana and Bodla, Navaneeth and Zhou, Tianyi and Goldstein, Tom},
  journal = {arXiv preprint arXiv:2612.13992},
  year    = {2026}
}
```

## License

MIT. Rubric question wording and prompt structure are reproduced for research interoperability from [arXiv:2612.13992](https://arxiv.org/abs/2612.13992); all code and demo story cards in this repository are original.
