"""
Matching stage: cosine similarity + dual threshold.

Rather than a single accept/reject cutoff, matches are bucketed into three zones:
  - CONFIDENT : similarity >= CONFIDENT_MATCH_THRESHOLD -> auto-mark attendance
  - AMBIGUOUS : between AMBIGUOUS and CONFIDENT thresholds -> flagged for manual review
                (this is the zone that specifically catches look-alike / twin cases
                instead of silently accepting or rejecting them)
  - REJECTED  : below AMBIGUOUS_MATCH_THRESHOLD -> treated as unknown/no match
"""
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from app import config


@dataclass
class MatchResult:
    status: str                 # "confident" | "ambiguous" | "rejected"
    student_id: Optional[int]
    student_name: Optional[str]
    score: float                # top cosine similarity score
    runner_up_score: Optional[float] = None   # second-best score, useful for twin-case diagnostics
    runner_up_name: Optional[str] = None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def match_face(query_vec: np.ndarray, gallery: List[dict]) -> MatchResult:
    """
    gallery: list of {"student_id": int, "name": str, "embedding": np.ndarray}
    Compares the query vector against every enrolled embedding and returns
    the best match classified into confident / ambiguous / rejected.
    """
    if not gallery:
        return MatchResult(status="rejected", student_id=None, student_name=None, score=0.0)

    scored = []
    for entry in gallery:
        score = cosine_similarity(query_vec, entry["embedding"])
        scored.append((score, entry))

    scored.sort(key=lambda t: t[0], reverse=True)
    best_score, best_entry = scored[0]
    runner_up_score, runner_up_entry = (scored[1] if len(scored) > 1 else (None, None))

    if best_score >= config.CONFIDENT_MATCH_THRESHOLD:
        status = "confident"
    elif best_score >= config.AMBIGUOUS_MATCH_THRESHOLD:
        status = "ambiguous"
    else:
        status = "rejected"

    return MatchResult(
        status=status,
        student_id=best_entry["student_id"] if status != "rejected" else None,
        student_name=best_entry["name"] if status != "rejected" else None,
        score=best_score,
        runner_up_score=runner_up_score,
        runner_up_name=runner_up_entry["name"] if runner_up_entry else None,
    )
