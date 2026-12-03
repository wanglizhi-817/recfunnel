from __future__ import annotations

import math
import random
from pathlib import Path

from .io import write_csv


FIELDS = (
    "request_id", "user_id", "item_id", "split", "source", "is_fresh", "is_tail", "label", "utility",
    "feature_relevance", "feature_popularity", "feature_freshness", "feature_price", "teacher_score",
    "recall_score", "prerank_score", "rank_score", "kept_recall", "kept_prerank", "kept_rank",
)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))


def generate_demo(path: str | Path, requests: int = 240, candidates: int = 70, seed: int = 2026) -> Path:
    """Create an observable full-flow sample with a deliberate popularity-biased pre-ranker."""
    rng = random.Random(seed)
    rows = []
    sources = ("collaborative", "semantic", "fresh_pool", "merchant")
    for request_index in range(requests):
        split = "train" if request_index < int(requests * 0.7) else "eval"
        group = []
        intent = rng.uniform(-0.5, 0.5)
        for candidate_index in range(candidates):
            source = sources[candidate_index % len(sources)]
            fresh = source == "fresh_pool" or rng.random() < 0.12
            tail = source in {"semantic", "merchant"} and rng.random() < 0.42
            relevance = rng.gauss(0.0, 1.0) + intent
            popularity = max(-2.2, min(2.5, rng.gauss(0.65 if not tail else -0.75, 0.75)))
            freshness = max(0.0, min(1.0, rng.random() * (1.0 if fresh else 0.35)))
            price = max(-1.2, min(2.0, rng.gauss(0.25 if source == "merchant" else 0.0, 0.65)))
            teacher = 1.65 * relevance + 0.40 * popularity + 0.75 * freshness + 0.55 * price + rng.gauss(0, 0.12)
            click_p = _sigmoid(teacher - 2.15)
            label = 1 if rng.random() < click_p else 0
            utility = max(0.0, (0.35 + 0.65 * label) * _sigmoid(teacher) * (1.0 + 0.42 * freshness + 0.30 * max(0.0, price)))
            recall_score = 0.95 * relevance + 1.05 * popularity + 0.08 * freshness + rng.gauss(0, 0.35)
            # The defect: popular incumbents dominate while fresh/tail value is under-modeled.
            prerank_score = 0.70 * relevance + 1.45 * popularity - 0.25 * freshness + 0.08 * price + rng.gauss(0, 0.30)
            rank_score = teacher + rng.gauss(0, 0.10)
            group.append({
                "request_id": f"r{request_index:05d}", "user_id": f"u{request_index % 96:04d}",
                "item_id": f"i{request_index:05d}_{candidate_index:03d}", "split": split, "source": source,
                "is_fresh": int(fresh), "is_tail": int(tail), "label": label, "utility": round(utility, 6),
                "feature_relevance": round(relevance, 6), "feature_popularity": round(popularity, 6),
                "feature_freshness": round(freshness, 6), "feature_price": round(price, 6),
                "teacher_score": round(teacher, 6), "recall_score": round(recall_score, 6),
                "prerank_score": round(prerank_score, 6), "rank_score": round(rank_score, 6),
            })
        recalled = {row["item_id"] for row in sorted(group, key=lambda x: x["recall_score"], reverse=True)[:45]}
        preranked = {row["item_id"] for row in sorted((x for x in group if x["item_id"] in recalled), key=lambda x: x["prerank_score"], reverse=True)[:16]}
        ranked = {row["item_id"] for row in sorted((x for x in group if x["item_id"] in preranked), key=lambda x: x["rank_score"], reverse=True)[:6]}
        for row in group:
            row["kept_recall"] = int(row["item_id"] in recalled)
            row["kept_prerank"] = int(row["item_id"] in preranked)
            row["kept_rank"] = int(row["item_id"] in ranked)
        rows.extend(group)
    return write_csv(path, rows, FIELDS)
