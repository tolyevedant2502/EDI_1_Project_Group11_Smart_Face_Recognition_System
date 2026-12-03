"""
Phase 5: Match / No Match / Uncertain logic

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
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def score_against_database(probe: np.ndarray, database: dict) -> dict:
    """
    database = {"Alice": [emb1, emb2, ...], "Bob": [emb1], ...}
    A person may have several stored embeddings; we keep their best score.
    """
    scores = {}
    for name, embeddings in database.items():
        if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
            embeddings = [embeddings]
        scores[name] = max(cosine_similarity(probe, e) for e in embeddings)
    return scores


def decide(probe: np.ndarray, database: dict) -> MatchResult:
    if not database:
        return MatchResult("NO MATCH", None, 0.0, 0.0, "Database is empty.")

    scores = score_against_database(probe, database)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    best_name, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0

    if best < NO_MATCH_THRESHOLD:
        return MatchResult(
            "NO MATCH", best_name, best, second,
            f"Best score {best:.2f} is below {NO_MATCH_THRESHOLD}.")

    if best < MATCH_THRESHOLD:
        return MatchResult(
            "UNCERTAIN", best_name, best, second,
            f"Best score {best:.2f} is between {NO_MATCH_THRESHOLD} and "
            f"{MATCH_THRESHOLD}. Try better lighting or a clearer face.")

    if (best - second) < MIN_MARGIN:
        return MatchResult(
            "UNCERTAIN", best_name, best, second,
            f"Score {best:.2f} is high, but the 2nd closest person scored "
            f"{second:.2f}. Too close to separate.")

    return MatchResult(
        "MATCH", best_name, best, second,
        f"Score {best:.2f} >= {MATCH_THRESHOLD} with a clear margin over "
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