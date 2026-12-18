# ANIMACT Evaluation Report

Evaluated **24 clips** across **8 stories**.

## 1. Model Leaderboard (Overall Rubric)

| Rank | Model | Clips | Mean Score (item-weighted) | Mean Score (axis-weighted) | Clean-Clip Rate | Median Failed Axes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | synthetic-strong | 8 | 0.965 | 0.953 | 0.125 | 1.5 |
| 2 | synthetic-mid | 8 | 0.851 | 0.808 | 0.000 | 5.5 |
| 3 | synthetic-weak | 8 | 0.726 | 0.701 | 0.000 | 8.5 |

## 2. Overall Criteria (OR1–OR14)

| Axis | synthetic-strong | synthetic-mid | synthetic-weak |
| --- | --- | --- | --- |
| OR1 Cast & props present | 1.000 | 0.823 | 0.448 |
| OR2 Motion smoothness | 0.750 | 0.625 | 0.500 |
| OR3 Appearance consistency | 1.000 | 0.975 | 0.925 |
| OR4 Cast count | 0.917 | 0.875 | 0.708 |
| OR5 Setting stability | 0.875 | 0.750 | 0.875 |
| OR6 Placement & spatial sense | 1.000 | 0.917 | 0.917 |
| OR7 Within-shot stability | 1.000 | 0.938 | 0.812 |
| OR8 Cross-cut continuity | 1.000 | 0.750 | 0.750 |
| OR9 Action coverage | 0.969 | 0.812 | 0.562 |
| OR10 Fine details | 0.904 | 0.796 | 0.487 |
| OR11 Physics & deformation | 1.000 | 0.625 | 1.000 |
| OR12 Pacing | 1.000 | 0.750 | 0.250 |
| OR13 Action staging | 1.000 | 0.823 | 0.750 |
| OR14 Prop appearance stability | 1.000 | 0.880 | 0.960 |

## 3. Targeted Capability Probes (M1–M8)

| Probe | synthetic-strong | synthetic-mid | synthetic-weak |
| --- | --- | --- | --- |
| M1 Hard-motion integrity | 1.000 | 0.750 | 0.750 |
| M2 Prop binding | 1.000 | 1.000 | 0.667 |
| M3 Interaction | 0.750 | 0.750 | 1.000 |
| M4 Occlusion | 1.000 | 0.750 | 0.500 |
| M5 Look-alike | 1.000 | 0.750 | 0.750 |
| M6 Twin | 1.000 | 1.000 | 0.400 |
| M7 Handover | 0.667 | 1.000 | 1.000 |
| M8 End-to-end persistence | 0.667 | 0.333 | 0.333 |

## 4. Pairwise Statistical Separation (Story Bootstrap + Holm Correction)

Following Appendix B (Table 7), a leaderboard is a **partial order**: adjacent models whose Holm-adjusted p >= 0.05 cannot be reliably distinguished.

| Adjacent Pair | Delta Mean Clip Score | Holm p | Verdict |
| --- | --- | --- | --- |
| synthetic-strong > synthetic-mid | 0.113 | 0.012 | separated |
| synthetic-mid > synthetic-weak | 0.125 | 0.012 | separated |

## 5. Failure Accumulation Across Axes

- **Clean-clip rate** (0 failed axes): **0.042**

| k Most-Frequent Axes Forgiven | Axis Forgiven at Step k | Clean-Clip Rate |
| --- | --- | --- |
| 0 | - | 0.042 |
| 1 | OR10 | 0.083 |
| 2 | OR9 | 0.125 |
| 3 | OR1 | 0.125 |
| 4 | OR13 | 0.125 |
| 5 | OR2 | 0.125 |
| 6 | OR4 | 0.208 |
| 7 | OR6 | 0.208 |
| 8 | OR7 | 0.250 |
| 9 | OR12 | 0.250 |
| 10 | OR5 | 0.250 |

## 6. Reference Load vs. Prompt Length (Partial Spearman)

Controls for prompt word count (rank-residualized), following Section 3.3 / Appendix B.

| Axis | Partial Spearman with Reference Load |
| --- | --- |
| OR1 Cast & props present | -0.018 |
| OR3 Appearance consistency | 0.065 |
| OR10 Fine details | -0.081 |
| OR14 Prop appearance stability | -0.159 |
