"""
Match / No Match / Uncertain logic

Takes a face embedding (e.g. 512-d ArcFace vector from Phase 4) and compares it
with the registered people in the database (Phase 3). Returns one of:
    MATCH      - confident it is a registered person
    NO MATCH   - confident it is nobody in the database
    UNCERTAIN  - score falls in the grey zone, or two people are too close

Only needs numpy. Run this file directly to see a demo with fake embeddings.
"""

from dataclasses import dataclass
import numpy as np

# ---------------- Tunable settings ----------------
MATCH_THRESHOLD = 0.50      # score >= this  -> candidate for MATCH
NO_MATCH_THRESHOLD = 0.35   # score <  this  -> NO MATCH
MIN_MARGIN = 0.05           # best must beat 2nd-best person by at least this
# Scores between NO_MATCH_THRESHOLD and MATCH_THRESHOLD -> UNCERTAIN
# --------------------------------------------------


@dataclass
class MatchResult:
    decision: str            # "MATCH", "NO MATCH" or "UNCERTAIN"
    best_name: str | None    # closest registered person
    best_score: float        # cosine similarity with that person
    second_score: float      # similarity with the next-closest person
    reason: str              # plain-English explanation


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid or incompatible embeddings.")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        raise ValueError("Zero-length embedding.")
    return float(np.clip(np.dot(a, b) / denom, -1, 1))


def score_against_database(probe: np.ndarray, database: dict) -> dict:
    """
    database = {"Alice": [emb1, emb2, ...], "Bob": [emb1], ...}
    A person may have several stored embeddings; we keep their best score.
    """
    scores = {}
    for name, embeddings in database.items():
        if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
            embeddings = [embeddings]
        if embeddings is None:
            continue
        valid_scores = []
        for embedding in embeddings:
            try:
                valid_scores.append(cosine_similarity(probe, embedding))
            except ValueError:
                continue
        if valid_scores:
            scores[name] = max(valid_scores)
    return scores


def decide(probe: np.ndarray, database: dict, match_threshold=MATCH_THRESHOLD, no_match_threshold=NO_MATCH_THRESHOLD, min_margin=MIN_MARGIN) -> MatchResult:
    if not -1 <= no_match_threshold < match_threshold <= 1 or not 0 <= min_margin <= 2:
        raise ValueError("Invalid matching thresholds.")
    if not database:
        return MatchResult("NO MATCH", None, 0.0, 0.0, "Database is empty.")

    scores = score_against_database(probe, database)
    if not scores:
        return MatchResult(
            "NO MATCH", None, 0.0, 0.0,
            "No valid registered embeddings are available.",
        )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    best_name, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0

    if best < no_match_threshold:
        return MatchResult(
            "NO MATCH", best_name, best, second,
            f"Best score {best:.2f} is below {no_match_threshold}.")

    if best < match_threshold:
        return MatchResult(
            "UNCERTAIN", best_name, best, second,
            f"Best score {best:.2f} is between {no_match_threshold} and "
            f"{match_threshold}. Try better lighting or a clearer face.")

    if len(ranked) > 1 and (best - second) < min_margin:
        return MatchResult(
            "UNCERTAIN", best_name, best, second,
            f"Score {best:.2f} is high, but the 2nd closest person scored "
            f"{second:.2f}. Too close to separate.")

    return MatchResult(
        "MATCH", best_name, best, second,
        f"Score {best:.2f} >= {match_threshold} with a clear margin over "
        f"the next person ({second:.2f}).")


# ---------------- Demo with fake data ----------------
def _noisy(vec, amount, rng):
    return vec + rng.normal(0, amount, vec.shape)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    alice, bob, stranger = (rng.normal(size=512) for _ in range(3))

    db = {"Alice": [alice], "Bob": [bob]}

    tests = {
        "Alice (small noise)": _noisy(alice, 0.5, rng),
        "Alice (heavy noise)": _noisy(alice, 2.0, rng),
        "Unknown stranger":    stranger,
    }

    for label, probe in tests.items():
        r = decide(probe, db)
        print(f"{label:22s} -> {r.decision:10s} "
              f"(closest: {r.best_name}, score {r.best_score:.2f})")
        print(f"{'':22s}    {r.reason}\n")
        
