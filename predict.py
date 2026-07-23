"""Predict End-of-Turn probabilities for unseen data.

Usage:
    py predict.py --data_dir <folder> --out predictions.csv

Loads a saved model from model.joblib and generates p_eot predictions
for every pause in labels.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np
import joblib

# Add the script's directory to path so features modules can be found
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from features import load_wav
from features_extended import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Data folder with audio/ and labels.csv")
    ap.add_argument("--out", default="predictions.csv", help="Output CSV path")
    ap.add_argument("--model", default=None, help="Path to model.joblib (default: same dir as this script)")
    args = ap.parse_args()

    # Find model file
    if args.model is not None:
        model_path = args.model
    else:
        model_path = os.path.join(script_dir, "model.joblib")

    if not os.path.exists(model_path):
        print(f"ERROR: model file not found at {model_path}")
        sys.exit(1)

    # Load model
    saved = joblib.load(model_path)
    print(f"Loaded model from {model_path}")
    print(f"  CV AUC: {saved.get('cv_auc', 'N/A')}")
    print(f"  Type: {saved.get('type', 'single')}")

    # Load labels
    labels_path = os.path.join(args.data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_path)))
    print(f"  {len(rows)} pauses to predict")

    # Group by turn
    turns = {}
    for r in rows:
        tid = r["turn_id"]
        if tid not in turns:
            turns[tid] = []
        turns[tid].append(r)

    # Extract features
    cache = {}
    X = []
    keys = []

    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]

        tid = r["turn_id"]
        pause_idx = int(r["pause_index"])
        turn_rows = turns[tid]
        total_pauses = len(turn_rows)
        all_starts = [float(tr["pause_start"]) for tr in turn_rows]

        feat = extract_features(
            x, sr,
            pause_start=float(r["pause_start"]),
            pause_index=pause_idx,
            total_pauses_in_turn=total_pauses,
            all_pause_starts=all_starts,
        )
        X.append(feat)
        keys.append((r["turn_id"], r["pause_index"]))

    X = np.array(X)

    # Predict
    if saved.get("type") == "ensemble":
        models = saved["models"]
        weights = saved["weights"]
        probs = np.zeros(len(X), dtype=np.float64)
        for name, model in models.items():
            w = weights.get(name, 0.0)
            if w > 0:
                probs += w * model.predict_proba(X)[:, 1]
    else:
        clf = saved["model"]
        probs = clf.predict_proba(X)[:, 1]

    # Write predictions
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), p in zip(keys, probs):
            w.writerow([tid, pi, f"{p:.4f}"])

    print(f"Wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
