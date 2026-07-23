"""Analyze errors and features to understand model behavior."""
import csv
import os
import numpy as np
import joblib
from features import load_wav
from features_extended import extract_features, get_feature_names


def main():
    # Load model
    saved = joblib.load("model.joblib")
    clf = saved["model"]

    for lang, data_dir in [("English", "../eot_data/english"), ("Hindi", "../eot_data/hindi")]:
        print(f"\n{'='*60}")
        print(f"Analyzing {lang} predictions...")

        rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
        turns = {}
        for r in rows:
            tid = r["turn_id"]
            if tid not in turns:
                turns[tid] = []
            turns[tid].append(r)

        cache = {}
        X, y_true, keys = [], [], []
        for r in rows:
            path = os.path.join(data_dir, r["audio_file"])
            if path not in cache:
                cache[path] = load_wav(path)
            x, sr = cache[path]
            tid = r["turn_id"]
            pause_idx = int(r["pause_index"])
            turn_rows = turns[tid]
            all_starts = [float(tr["pause_start"]) for tr in turn_rows]

            feat = extract_features(x, sr, float(r["pause_start"]), pause_idx,
                                    len(turn_rows), all_starts)
            X.append(feat)
            y_true.append(r["label"])
            keys.append((r["turn_id"], r["pause_index"], r["label"],
                         float(r["pause_start"]),
                         float(r["pause_end"]) - float(r["pause_start"])))

        X = np.array(X)
        probs = clf.predict_proba(X)[:, 1]

        # Check hold pauses with high p_eot (false positives)
        print("\nHold pauses with HIGHEST p_eot (most likely false cutoffs):")
        hold_indices = [i for i, k in enumerate(keys) if k[2] == "hold"]
        hold_probs = [(probs[i], keys[i]) for i in hold_indices]
        hold_probs.sort(key=lambda x: x[0], reverse=True)
        for p, k in hold_probs[:10]:
            print(f"  p_eot={p:.3f} turn={k[0]} pause_idx={k[1]} "
                  f"pause_start={k[3]:.1f}s duration={k[4]:.2f}s")

        # Check EOT pauses with low p_eot (false negatives)
        print("\nEOT pauses with LOWEST p_eot (most likely missed):")
        eot_indices = [i for i, k in enumerate(keys) if k[2] == "eot"]
        eot_probs = [(probs[i], keys[i]) for i in eot_indices]
        eot_probs.sort(key=lambda x: x[0])
        for p, k in eot_probs[:10]:
            print(f"  p_eot={p:.3f} turn={k[0]} pause_idx={k[1]} "
                  f"pause_start={k[3]:.1f}s duration={k[4]:.2f}s")

        # Distribution stats
        hold_scores = [probs[i] for i in hold_indices]
        eot_scores = [probs[i] for i in eot_indices]
        print(f"\nHold p_eot: mean={np.mean(hold_scores):.3f} "
              f"median={np.median(hold_scores):.3f} "
              f"std={np.std(hold_scores):.3f}")
        print(f"EOT  p_eot: mean={np.mean(eot_scores):.3f} "
              f"median={np.median(eot_scores):.3f} "
              f"std={np.std(eot_scores):.3f}")

        # Feature stats for hold vs eot
        feat_names = get_feature_names()
        if feat_names:
            print(f"\nFeature differences (EOT mean - Hold mean):")
            for j, name in enumerate(feat_names):
                hold_vals = X[hold_indices, j]
                eot_vals = X[eot_indices, j]
                diff = eot_vals.mean() - hold_vals.mean()
                if abs(diff) > 0.01:
                    print(f"  {name:40s} hold={hold_vals.mean():8.3f} "
                          f"eot={eot_vals.mean():8.3f} diff={diff:+8.3f}")


if __name__ == "__main__":
    main()
