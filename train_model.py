"""Train an End-of-Turn detector with proper regularization.

Usage:
    py train_model.py --data_dir_en ../eot_data/english --data_dir_hi ../eot_data/hindi

Trains on both languages jointly, saves model.joblib.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from features import load_wav
from features_extended import extract_features, get_feature_names


def load_data(data_dir):
    """Load audio and labels from a data directory."""
    labels_path = os.path.join(data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_path)))
    turns = {}
    for r in rows:
        tid = r["turn_id"]
        if tid not in turns:
            turns[tid] = []
        turns[tid].append(r)
    return rows, turns


def extract_all_features(data_dir, rows, turns):
    """Extract features for all pauses in a dataset."""
    cache = {}
    X, y, groups, keys = [], [], [], []

    for r in rows:
        path = os.path.join(data_dir, r["audio_file"])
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
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(tid)
        keys.append((tid, r["pause_index"]))

    return np.array(X), np.array(y), groups, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir_en", default=None, help="English data directory")
    ap.add_argument("--data_dir_hi", default=None, help="Hindi data directory")
    ap.add_argument("--model_out", default="model.joblib", help="Output model path")
    ap.add_argument("--pred_en", default="pred_en.csv", help="English predictions output")
    ap.add_argument("--pred_hi", default="pred_hi.csv", help="Hindi predictions output")
    args = ap.parse_args()

    all_X, all_y, all_groups, all_keys = [], [], [], []
    dataset_indices = {}

    for label, data_dir in [("en", args.data_dir_en), ("hi", args.data_dir_hi)]:
        if data_dir is None:
            continue
        print(f"\n{'='*60}")
        print(f"Loading {label} data from {data_dir}...")
        rows, turns = load_data(data_dir)
        print(f"  {len(rows)} pauses across {len(turns)} turns")

        t0 = time.time()
        X, y, groups, keys = extract_all_features(data_dir, rows, turns)
        elapsed = time.time() - t0
        print(f"  Feature extraction: {elapsed:.1f}s ({X.shape[1]} features)")
        print(f"  Class balance: {np.mean(y):.1%} EOT, {1-np.mean(y):.1%} hold")

        start_idx = len(all_X)
        for i in range(len(X)):
            all_X.append(X[i])
            all_y.append(y[i])
            all_groups.append(f"{label}__{groups[i]}")
            all_keys.append((label, keys[i]))
        dataset_indices[label] = (start_idx, start_idx + len(X))

    all_X = np.array(all_X)
    all_y = np.array(all_y)
    all_groups = np.array(all_groups)

    print(f"\n{'='*60}")
    print(f"Combined: {len(all_X)} samples, {all_X.shape[1]} features")
    print(f"Class balance: {np.mean(all_y):.1%} EOT, {1-np.mean(all_y):.1%} hold")

    # ─── Cross-validation with multiple models ──────────────────────
    print(f"\n{'='*60}")
    print("Cross-validation (5-fold GroupKFold by turn)...")

    # Create proper group labels for GroupKFold
    unique_groups = list(set(all_groups))
    group_ids = np.array([unique_groups.index(g) for g in all_groups])

    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)

    models_to_try = {
        "GBT_light": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            min_samples_leaf=10, subsample=0.8, random_state=42,
        ),
        "GBT_med": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.08,
            min_samples_leaf=8, subsample=0.8, random_state=42,
        ),
        "GBT_reg": GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            min_samples_leaf=15, subsample=0.7, random_state=42,
        ),
        "RF": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            class_weight="balanced", random_state=42,
        ),
        "LR": LogisticRegression(
            max_iter=2000, C=1.0, class_weight="balanced", random_state=42,
        ),
        "LR_strong": LogisticRegression(
            max_iter=2000, C=0.1, class_weight="balanced", random_state=42,
        ),
    }

    scaler = StandardScaler()

    best_model_name = None
    best_cv_auc = 0

    for name, model in models_to_try.items():
        aucs = []
        for tr_idx, te_idx in gkf.split(all_X, all_y, group_ids):
            X_tr = all_X[tr_idx]
            X_te = all_X[te_idx]

            if name.startswith("LR"):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_tr)
                X_te = sc.transform(X_te)

            model_clone = type(model)(**model.get_params())
            model_clone.fit(X_tr, all_y[tr_idx])
            probs = model_clone.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(all_y[te_idx], probs)
            aucs.append(auc)

        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        print(f"  {name:15s}: AUC = {mean_auc:.4f} (+/- {std_auc:.4f})")

        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_model_name = name

    print(f"\nBest model: {best_model_name} (CV AUC = {best_cv_auc:.4f})")

    # ─── Final ensemble: blend top models ──────────────────────────
    print(f"\n{'='*60}")
    print("Building final ensemble model...")

    # Train individual models for blending via out-of-fold predictions
    oof_preds = {}
    fitted_models = {}

    # Models to ensemble
    ensemble_configs = {
        "gbt1": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            min_samples_leaf=10, subsample=0.8, random_state=42,
        ),
        "gbt2": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.08,
            min_samples_leaf=8, subsample=0.8, random_state=42,
        ),
        "gbt3": GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            min_samples_leaf=15, subsample=0.7, random_state=42,
        ),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            class_weight="balanced", random_state=42,
        ),
    }

    # Compute out-of-fold predictions for each model
    for name, model in ensemble_configs.items():
        oof = np.zeros(len(all_y), dtype=np.float64)
        for tr_idx, te_idx in gkf.split(all_X, all_y, group_ids):
            m = type(model)(**model.get_params())
            m.fit(all_X[tr_idx], all_y[tr_idx])
            oof[te_idx] = m.predict_proba(all_X[te_idx])[:, 1]
        oof_preds[name] = oof
        oof_auc = roc_auc_score(all_y, oof)
        print(f"  {name} OOF AUC: {oof_auc:.4f}")

    # Find best weighted blend via grid search
    best_blend_auc = 0
    best_weights = None
    model_names = list(ensemble_configs.keys())
    n_models = len(model_names)

    # Simple equal-weight blend first
    avg_oof = np.mean([oof_preds[n] for n in model_names], axis=0)
    avg_auc = roc_auc_score(all_y, avg_oof)
    print(f"  Equal-weight blend OOF AUC: {avg_auc:.4f}")

    # Grid search over weights (normalized)
    from itertools import product
    weight_options = [0.0, 0.25, 0.5, 0.75, 1.0]
    for ws in product(weight_options, repeat=n_models):
        total = sum(ws)
        if total < 0.01:
            continue
        w = np.array(ws) / total
        blended = sum(w[i] * oof_preds[model_names[i]] for i in range(n_models))
        auc = roc_auc_score(all_y, blended)
        if auc > best_blend_auc:
            best_blend_auc = auc
            best_weights = dict(zip(model_names, w))

    print(f"\n  Best blend weights: {best_weights}")
    print(f"  Best blend OOF AUC: {best_blend_auc:.4f}")

    # ─── Train final models on ALL data ────────────────────────────
    print(f"\n{'='*60}")
    print("Training final models on all data...")
    final_models = {}
    for name, model in ensemble_configs.items():
        m = type(model)(**model.get_params())
        m.fit(all_X, all_y)
        final_models[name] = m

    # Feature importances from GBT
    feat_names = get_feature_names()
    if feat_names and "gbt1" in final_models:
        importances = final_models["gbt1"].feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        print("\nTop 15 features (from gbt1):")
        for i, idx in enumerate(sorted_idx[:15]):
            print(f"  {i+1:2d}. {feat_names[idx]:40s} {importances[idx]:.4f}")

    # ─── Save model ───────────────────────────────────────────────
    joblib.dump({
        "models": final_models,
        "weights": best_weights,
        "feature_names": feat_names,
        "cv_auc": best_blend_auc,
        "type": "ensemble",
    }, args.model_out)
    print(f"\nModel saved to {args.model_out}")

    # ─── Generate predictions ─────────────────────────────────────
    # Compute blended probabilities
    probs_all = {}
    for name, model in final_models.items():
        probs_all[name] = model.predict_proba(all_X)[:, 1]

    probs = sum(best_weights[n] * probs_all[n] for n in model_names)

    for label, pred_path in [("en", args.pred_en), ("hi", args.pred_hi)]:
        if label not in dataset_indices:
            continue
        start, end = dataset_indices[label]
        with open(pred_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["turn_id", "pause_index", "p_eot"])
            for i in range(start, end):
                _, (tid, pi) = all_keys[i]
                w.writerow([tid, pi, f"{probs[i]:.4f}"])
        print(f"Wrote {end - start} predictions -> {pred_path}")

    # Final stats
    train_auc = roc_auc_score(all_y, probs)
    print(f"\nTrain set AUC: {train_auc:.4f}")
    print(f"OOF blend AUC: {best_blend_auc:.4f} (this is the honest estimate)")


if __name__ == "__main__":
    main()
