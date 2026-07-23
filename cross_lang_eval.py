"""Cross-language evaluation: train on one language, test on the other.
This reveals what truly generalizes vs what's language-specific."""
import csv
import os
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from features import load_wav
from features_extended import extract_features, get_feature_names


def load_and_extract(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    turns = {}
    for r in rows:
        tid = r["turn_id"]
        if tid not in turns:
            turns[tid] = []
        turns[tid].append(r)

    cache = {}
    X, y, groups = [], [], []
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
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(tid)
    return np.array(X), np.array(y), groups


print("Extracting English features...")
X_en, y_en, g_en = load_and_extract("../eot_data/english")
print("Extracting Hindi features...")
X_hi, y_hi, g_hi = load_and_extract("../eot_data/hindi")

clf = GradientBoostingClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    min_samples_leaf=10, subsample=0.8, random_state=42)

# Train EN, test HI
clf.fit(X_en, y_en)
p_hi = clf.predict_proba(X_hi)[:, 1]
auc_hi = roc_auc_score(y_hi, p_hi)
print(f"\nTrain English -> Test Hindi: AUC = {auc_hi:.4f}")

# Train HI, test EN
clf2 = GradientBoostingClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    min_samples_leaf=10, subsample=0.8, random_state=42)
clf2.fit(X_hi, y_hi)
p_en = clf2.predict_proba(X_en)[:, 1]
auc_en = roc_auc_score(y_en, p_en)
print(f"Train Hindi -> Test English: AUC = {auc_en:.4f}")

# Feature importances from the cross-lingual model
feat_names = get_feature_names()
imp_en = clf.feature_importances_
imp_hi = clf2.feature_importances_
print(f"\nTop cross-lingual features (train EN model):")
for i, idx in enumerate(np.argsort(imp_en)[::-1][:15]):
    print(f"  {i+1:2d}. {feat_names[idx]:40s} {imp_en[idx]:.4f}")
print(f"\nTop cross-lingual features (train HI model):")
for i, idx in enumerate(np.argsort(imp_hi)[::-1][:15]):
    print(f"  {i+1:2d}. {feat_names[idx]:40s} {imp_hi[idx]:.4f}")
