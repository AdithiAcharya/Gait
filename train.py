#!/usr/bin/env python3
"""Unified training script for gait identification.

Replaces legacy train_model.py (TCN prototype) and train_simple_model.py (RandomForest).
Currently implements the RandomForest + statistical window feature pipeline.

Usage (basic):
  python train.py --labels data/labels.csv --json-dir outputs/json_data --out-model outputs/final_optimized_model.joblib

Optional:
  --no-grid         Skip hyperparameter search and use default RF params
  --test-size 0.25  Adjust test split
  --n-estimators 300 (when --no-grid)

Outputs:
  - Trained model (.joblib)
  - metrics JSON (accuracy, classification report) next to model
  - feature_meta JSON describing feature engineering settings
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Ensure project root on path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
from core.gait_data_preprocessing import GaitDataPreprocessor  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train gait identification RandomForest model")
    p.add_argument("--labels", default="data/labels.csv", help="CSV with columns: video_path,participant,label")
    p.add_argument("--json-dir", default="outputs/json_data", help="Base directory containing extracted JSON keypoints")
    p.add_argument("--out-model", default="outputs/final_optimized_model.joblib", help="Path to save trained model")
    p.add_argument("--test-size", type=float, default=0.30, help="Test split fraction")
    p.add_argument("--random-state", type=int, default=42, help="Random seed")
    p.add_argument("--no-grid", action="store_true", help="Skip GridSearchCV and use default RF parameters")
    # Fast overrides when skipping grid
    p.add_argument("--n-estimators", type=int, default=200, help="RF n_estimators (only if --no-grid)")
    p.add_argument("--max-depth", type=int, default=None, help="RF max_depth (only if --no-grid)")
    p.add_argument("--min-samples-split", type=int, default=2, help="RF min_samples_split (only if --no-grid)")
    p.add_argument("--min-samples-leaf", type=int, default=1, help="RF min_samples_leaf (only if --no-grid)")
    return p.parse_args()


def load_windows(labels_csv: str, json_base: str):
    df_labels = pd.read_csv(labels_csv)
    preprocessor = GaitDataPreprocessor()
    all_windows, all_labels = [], []
    for _, row in tqdm(df_labels.iterrows(), total=df_labels.shape[0], desc="Preprocessing Videos"):
        video_path = row['video_path']
        participant_name, label = row['participant'], row['label']
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        full_json_path = os.path.join(json_base, participant_name, video_name, 'mediapipe')
        if not os.path.isdir(full_json_path):
            continue
        try:
            processed = preprocessor.process_video_sequence(full_json_path)
            windows = processed['windows']
            if windows.shape[0] > 0:
                all_windows.append(windows)
                all_labels.extend([label] * len(windows))
        except Exception:
            continue
    if not all_windows:
        raise RuntimeError("No windows extracted. Ensure JSON keypoints are generated in outputs/json_data.")
    X = np.vstack(all_windows)
    y = np.array(all_labels)
    return X, y


def engineer_features(X: np.ndarray):
    # X shape: (samples, window_size, num_features)
    X_mean = np.mean(X, axis=1)
    X_std = np.std(X, axis=1)
    X_min = np.min(X, axis=1)
    X_max = np.max(X, axis=1)
    X_engineered = np.hstack([X_mean, X_std, X_min, X_max])
    meta = {
        "window_size": X.shape[1],
        "per_timestep_features": X.shape[2],
        "aggregation_stats": ["mean", "std", "min", "max"],
        "engineered_dim": int(X_engineered.shape[1])
    }
    return X_engineered, meta


def train_model(Xe, y, args):
    X_train, X_test, y_train, y_test = train_test_split(
        Xe, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    if args.no_grid:
        rf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            class_weight='balanced',
            random_state=args.random_state,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        best_model = rf
        best_params = rf.get_params()
    else:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [20, 30, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        base = RandomForestClassifier(random_state=args.random_state, class_weight='balanced', n_jobs=-1)
        search = GridSearchCV(base, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    # Derive class names from unique labels sorted
    unique_labels = sorted(list(set(y)))
    class_report = classification_report(y_test, y_pred, labels=unique_labels, zero_division=0)
    return best_model, {
        "accuracy": acc,
        "best_params": best_params,
        "classes": unique_labels,
        "classification_report_text": class_report
    }


def save_artifacts(model, metrics: dict, feature_meta: dict, path: str):
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path_obj)
    metrics_path = path_obj.with_suffix('.metrics.json')
    feature_meta_path = path_obj.with_suffix('.featuremeta.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    with open(feature_meta_path, 'w', encoding='utf-8') as f:
        json.dump(feature_meta, f, indent=2)
    print(f"Saved model -> {path_obj}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved feature meta -> {feature_meta_path}")


def main():
    args = parse_args()
    print("--- Loading windows ---")
    X, y = load_windows(args.labels, args.json_dir)
    print(f"Windows shape: {X.shape}; labels: {len(y)}")
    print("--- Engineering features ---")
    Xe, feature_meta = engineer_features(X)
    print(f"Engineered feature shape: {Xe.shape}")
    print("--- Training model ---")
    model, metrics = train_model(Xe, y, args)
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print("--- Saving artifacts ---")
    save_artifacts(model, metrics, feature_meta, args.out_model)
    print("Done.")

if __name__ == "__main__":
    main()
