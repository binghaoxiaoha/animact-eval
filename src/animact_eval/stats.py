"""Statistical analyses matching ANIMACT (arXiv:2612.13992).

Implements Spearman and rank-residualized partial Spearman correlations,
story-level bootstrap CIs, pairwise model comparisons with Holm correction
(Appendix B, Table 7), and AI-judge vs. human agreement metrics (Table 1).
Pure Python standard library.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .aggregate import applicable_items, clip_score
from .scoring import ClipScore


def rankdata(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 2 or len(x) != len(y):
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if denom == 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denom


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 2 or len(x) != len(y):
        return None
    return pearson(rankdata(x), rankdata(y))


def _residualize(target: Sequence[float], covariate: Sequence[float]) -> List[float]:
    mc = sum(covariate) / len(covariate)
    mt = sum(target) / len(target)
    dc = [c - mc for c in covariate]
    denom = sum(c * c for c in dc)
    if denom == 0:
        return [t - mt for t in target]
    beta = sum((t - mt) * c for t, c in zip(target, dc)) / denom
    return [(t - mt) - beta * c for t, c in zip(target, dc)]


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> Optional[float]:
    """Spearman correlation of x and y after removing the rank effect of z (Appendix B)."""
    if len(x) < 3 or not (len(x) == len(y) == len(z)):
        return None
    rx = _residualize(rankdata(x), rankdata(z))
    ry = _residualize(rankdata(y), rankdata(z))
    return pearson(rx, ry)


def story_bootstrap_means(
    clips: List[ClipScore],
    models: Sequence[str],
    weighting: str = "item",
    n_resamples: int = 2000,
    seed: int = 42,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    by_story: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for c in clips:
        if c.model_name in models:
            s = clip_score(c, weighting)
            if s is not None:
                by_story[c.task_id][c.model_name].append(s)
    story_ids = sorted(by_story)
    if not story_ids:
        return {}, []

    def means_for(sample_ids: Iterable[str]) -> Dict[str, float]:
        buckets: Dict[str, List[float]] = defaultdict(list)
        for sid in sample_ids:
            for m in models:
                vals = by_story[sid].get(m)
                if vals:
                    buckets[m].append(sum(vals) / len(vals))
        return {m: sum(v) / len(v) for m, v in buckets.items() if v}

    observed = means_for(story_ids)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_resamples):
        sample = [story_ids[rng.randrange(len(story_ids))] for _ in story_ids]
        boots.append(means_for(sample))
    return observed, boots


def holm_adjust(pvals: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[Tuple[str, str], float] = {}
    running_max = 0.0
    for rank, (pair, p) in enumerate(ordered):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[pair] = running_max
    return adjusted


def pairwise_model_tests(
    clips: List[ClipScore],
    weighting: str = "item",
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict:
    models = sorted({c.model_name for c in clips})
    observed, boots = story_bootstrap_means(clips, models, weighting, n_resamples, seed)
    if len(models) < 2 or not boots:
        return {"models": models, "observed_means": observed, "pairwise": {}, "adjacent": []}

    ranked = sorted(models, key=lambda m: observed.get(m, -1.0), reverse=True)
    pvals: Dict[Tuple[str, str], float] = {}
    diffs: Dict[Tuple[str, str], float] = {}
    for i, a in enumerate(ranked):
        for b in ranked[i + 1 :]:
            delta = observed.get(a, 0.0) - observed.get(b, 0.0)
            diffs[(a, b)] = delta
            le = sum(1 for s in boots if s.get(a, 0.0) - s.get(b, 0.0) <= 0.0)
            ge = sum(1 for s in boots if s.get(a, 0.0) - s.get(b, 0.0) >= 0.0)
            p = min(1.0, 2.0 * (min(le, ge) + 1) / (len(boots) + 1))
            pvals[(a, b)] = p

    holm = holm_adjust(pvals)
    pairwise = {
        f"{a} > {b}": {"delta": round(diffs[(a, b)], 4), "p_holm": round(holm[(a, b)], 4),
                       "separated": holm[(a, b)] < alpha}
        for (a, b) in pvals
    }
    adjacent = [
        {"pair": f"{ranked[i]} > {ranked[i + 1]}",
         "delta": round(diffs[(ranked[i], ranked[i + 1])], 4),
         "p_holm": round(holm[(ranked[i], ranked[i + 1])], 4),
         "verdict": "separated" if holm[(ranked[i], ranked[i + 1])] < alpha else "not separated"}
        for i in range(len(ranked) - 1)
    ]
    return {"models": ranked, "observed_means": observed, "pairwise": pairwise, "adjacent": adjacent}


def question_centered_spearman(
    x: Sequence[float],
    y: Sequence[float],
    question_ids: Sequence[str],
) -> Optional[float]:
    """Question-centred Spearman correlation (rho_c in Section 4 / Appendix A.8)."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, q in enumerate(question_ids):
        groups[q].append(idx)
    cx = [0.0] * len(x)
    cy = [0.0] * len(y)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        mx = sum(x[i] for i in indices) / len(indices)
        my = sum(y[i] for i in indices) / len(indices)
        for i in indices:
            cx[i] = round(x[i] - mx, 10)
            cy[i] = round(y[i] - my, 10)
    return spearman(cx, cy)


def judge_human_agreement(human: List[ClipScore], judge: List[ClipScore], n_resamples: int = 500, seed: int = 42) -> Dict:
    """Reproduces the Table 1 agreement protocol between two label sets."""
    j_map = {(c.task_id, c.model_name): c for c in judge}
    paired = [(h, j_map[(h.task_id, h.model_name)]) for h in human if (h.task_id, h.model_name) in j_map]
    if not paired:
        return {"n_paired_clips": 0}

    models = sorted({h.model_name for h, _ in paired})
    h_means: Dict[str, List[float]] = defaultdict(list)
    j_means: Dict[str, List[float]] = defaultdict(list)
    for h, j in paired:
        hs, js = clip_score(h, "axis"), clip_score(j, "axis")
        if hs is not None and js is not None:
            h_means[h.model_name].append(hs)
            j_means[j.model_name].append(js)
    h_model_means = [sum(h_means[m]) / len(h_means[m]) for m in models if h_means[m]]
    j_model_means = [sum(j_means[m]) / len(j_means[m]) for m in models if j_means[m]]
    rho = spearman(h_model_means, j_model_means) if len(h_model_means) >= 2 else None

    h_items = {(h.task_id, h.model_name, it.key): it for h, _ in paired for it in applicable_items(h)}
    j_items = {(j.task_id, j.model_name, it.key): it for j, _ in paired for it in applicable_items(j)}
    shared_keys = sorted(set(h_items) & set(j_items))

    cells_x, cells_y, cells_q = [], [], []
    for qcode in sorted({h_items[k].code for k in shared_keys}):
        for m in models:
            vals_h = [float(h_items[k].score) for k in shared_keys if h_items[k].code == qcode and k[1] == m]
            vals_j = [float(j_items[k].score) for k in shared_keys if j_items[k].code == qcode and k[1] == m]
            if vals_h and vals_j:
                cells_x.append(sum(vals_h) / len(vals_h))
                cells_y.append(sum(vals_j) / len(vals_j))
                cells_q.append(qcode)
    rho_c = question_centered_spearman(cells_x, cells_y, cells_q) if cells_x else None

    concordant, total_pairs = 0, 0
    by_q: Dict[str, Dict[str, Tuple[List[float], List[float]]]] = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for k in shared_keys:
        hi, ji = h_items[k], j_items[k]
        bucket = by_q[hi.code][k[1]]
        bucket[0].append(float(hi.score))
        bucket[1].append(float(ji.score))
    for q_models in by_q.values():
        q_means = {m: (sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1])) for m, v in q_models.items() if v[0]}
        ms = sorted(q_means)
        for i, m1 in enumerate(ms):
            for m2 in ms[i + 1 :]:
                dh = q_means[m1][0] - q_means[m2][0]
                dj = q_means[m1][1] - q_means[m2][1]
                if abs(dh) < 1e-9 or abs(dj) < 1e-9:
                    continue
                total_pairs += 1
                if (dh > 0) == (dj > 0):
                    concordant += 1

    labels_by_code: Dict[str, List[str]] = defaultdict(list)
    for k in shared_keys:
        if h_items[k].raw_label is not None:
            labels_by_code[h_items[k].code].append(str(h_items[k].raw_label))
    majority_label = {q: Counter(lbls).most_common(1)[0][0] for q, lbls in labels_by_code.items() if lbls}
    tp = fp = fn = 0
    for k in shared_keys:
        hi, ji = h_items[k], j_items[k]
        maj = majority_label.get(hi.code)
        if maj is None or hi.raw_label is None or ji.raw_label is None:
            continue
        human_minority = str(hi.raw_label) != maj
        judge_minority = str(ji.raw_label) != maj
        if human_minority and judge_minority:
            tp += 1
        elif not human_minority and judge_minority:
            fp += 1
        elif human_minority and not judge_minority:
            fn += 1

    return {
        "n_paired_clips": len(paired),
        "model_ranking_spearman": rho,
        "question_centered_spearman_model_level": rho_c,
        "question_ordering_concordance": (concordant / total_pairs) if total_pairs else None,
        "minority_recall": (tp / (tp + fn)) if (tp + fn) else None,
        "minority_precision": (tp / (tp + fp)) if (tp + fp) else None,
    }
