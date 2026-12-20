"""Live demo - the committee votes on real test flows, one row at a time.

Loads the saved committee from results/models/ (train it first with
`python src/pipeline.py` if missing) and classifies a small mixed sample
of the official test set, printing every model's vote, the fused score,
the majority decision and the ground truth.

Run:  python src/demo.py
"""

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import committee
from config import CAT_COLS, DROP_COLS, SEED, TARGET, TEST_CSV
from models import model_scores

N_SAMPLES = 12  # flows shown per demo run (6 normal + 6 attack)


def classify_rows(pre, models, threshold, rows, num_cols, cat_cols=None):
    """Score prepared feature rows and return per-flow vote details.

    Parameters
    ----------
    pre : fitted ColumnTransformer
    models : dict[str, estimator]
    threshold : float
        Recommended fusion threshold from committee_meta.
    rows : pandas.DataFrame
        Raw test rows (must contain the active categorical/numeric features,
        TARGET and attack_cat).
    num_cols : list[str]
    cat_cols : list[str], optional
        Active categorical columns; defaults to the official UNSW-NB15 fields.

    Returns
    -------
    list[dict]
        One dict per row: votes, scores, fused, decisions, truth, family.
    """
    if TARGET not in rows:
        raise ValueError(f"Demo rows must contain a '{TARGET}' column")
    if "attack_cat" not in rows:
        rows = rows.copy()
        rows["attack_cat"] = "Unknown"
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    X = pre.transform(rows[cat_cols + num_cols]).astype(np.float32)
    out = []
    for i in range(len(rows)):
        row = X[i : i + 1]
        scores = {n: float(model_scores(m, row)[0]) for n, m in models.items()}
        votes = [int(s >= 0.5) for s in scores.values()]
        fused = float(np.mean(list(scores.values())))
        out.append(
            {
                "votes": votes,
                "scores": scores,
                "fused": fused,
                "n_votes": sum(votes),
                "decision": "ATTACK" if sum(votes) >= 3 else "normal",
                "fusion_decision": "ATTACK" if fused >= threshold else "normal",
                "truth": int(rows[TARGET].iloc[i]),
                "family": str(rows["attack_cat"].iloc[i]).strip(),
            }
        )
    return out


def print_table(results):
    """Render the vote table to the console."""
    if not results:
        raise ValueError("No flows were supplied for the demo.")
    names = list(results[0]["scores"].keys())
    print(
        f"{'#':>3} | "
        + " | ".join(f"{n[:13]:>13}" for n in names)
        + " | votes | fused | MAJORITY | truth | majority result | fusion result"
    )
    print("-" * 150)
    ok_mv = ok_fus = 0
    for i, r in enumerate(results, 1):
        cells = " | ".join(
            f"{v:>10}({r['scores'][n]:.2f})" for n, v in zip(names, r["votes"])
        )
        truth = "attack" if r["truth"] == 1 else "normal"
        majority_correct = r["decision"].lower() == truth
        fusion_correct = r["fusion_decision"].lower() == truth
        majority_mark = (
            "OK"
            if majority_correct
            else "MISSED ATTACK"
            if r["truth"] == 1
            else "FALSE ALARM"
        )
        fusion_mark = (
            "OK"
            if fusion_correct
            else "MISSED ATTACK"
            if r["truth"] == 1
            else "FALSE ALARM"
        )
        ok_mv += majority_correct
        ok_fus += fusion_correct
        print(
            f"{i:>3} | {cells} | {r['n_votes']:>5}/5 | {r['fused']:.2f} | "
            f"{r['decision']:>7} | {truth} ({r['family']}) | "
            f"{majority_mark} | {fusion_mark}"
        )
    print("-" * 150)
    print(f"Majority voting : {ok_mv}/{len(results)} correct")
    print(
        f"Score fusion    : {ok_fus}/{len(results)} correct (threshold from validation)"
    )


def main():
    """Run the live voting demo on real UNSW-NB15 test flows.

    Loads the saved committee from results/models/ (run pipeline.py first),
    then prints each model's vote and the fused score for sample flows.
    """
    print("=" * 70)
    print("  UNSW-NB15 INTRUSION DETECTION - LIVE DEMO (Team Masters)")
    print("=" * 70)
    pre, models, threshold = committee.load_committee()
    print(
        f"[load] committee from results/models/ "
        f"({len(models)} models, threshold {threshold:.2f})"
    )

    test = pd.read_csv(TEST_CSV)
    num_cols = [c for c in test.columns if c not in DROP_COLS + CAT_COLS]
    sample = test.groupby("label").sample(n=N_SAMPLES // 2, random_state=SEED)
    results = classify_rows(pre, models, threshold, sample, num_cols)
    print(f"[data] {len(results)} flows sampled from the test set\n")
    print_table(results)
    print("\nVotes: 1 = the model says attack, with its attack score.")
    print("Majority rule: at least 3 of the 5 models must vote attack.")
    print(
        "Fusion rule : the mean attack score must reach the tuned "
        f"threshold {threshold:.2f}."
    )


if __name__ == "__main__":
    main()
