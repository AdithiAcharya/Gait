"""Inference pipeline utilities for gait identity prediction.

This module wraps the existing preprocessing components to provide a
simple callable that takes a video file path and returns a predicted
participant label using the trained RandomForest model.

Design goals:
 - Keep core training code untouched
 - Avoid duplicating heavy logic from core modules
 - Lazily load model once (singleton pattern via module global)
 - Produce consistent feature engineering matching train.py
"""
from __future__ import annotations

import os
import uuid
import shutil
from pathlib import Path
from typing import Dict, Any

import numpy as np
import joblib

from core.gait_data_preprocessing import GaitDataPreprocessor
from core.mediapipe_integration import MediaPipeProcessor


# Default model path (can be overridden at runtime)
MODEL_PATH = Path("outputs/final_optimized_model.joblib")
_MODEL = None  # Cached model instance


def load_model(model_path: Path | str = MODEL_PATH):
    """Load and cache the trained RandomForest model."""
    global _MODEL
    mp = Path(model_path)
    if _MODEL is None:
        if not mp.is_file():
            raise FileNotFoundError(
                f"Model file not found at {mp}. Train a model first or adjust MODEL_PATH."
            )
        _MODEL = joblib.load(mp)
    return _MODEL


def engineer_features(windows: np.ndarray) -> np.ndarray:
    """Replicates feature engineering from train.py (mean/std/min/max)."""
    if windows.ndim != 3:
        raise ValueError("Expected windows shape (n_windows, window_size, n_features)")
    X_mean = np.mean(windows, axis=1)
    X_std = np.std(windows, axis=1)
    X_min = np.min(windows, axis=1)
    X_max = np.max(windows, axis=1)
    return np.hstack([X_mean, X_std, X_min, X_max])


def majority_vote(preds: np.ndarray) -> Any:
    """Return the most frequent label (simple majority vote)."""
    if preds.size == 0:
        return None
    unique, counts = np.unique(preds, return_counts=True)
    return unique[np.argmax(counts)]


def predict_video_identity(
    video_path: str | Path,
    work_dir: str | Path = "runtime_sessions",
    model_path: str | Path = MODEL_PATH,
    cleanup: bool = True,
) -> Dict[str, Any]:
    """Full inference for a single uploaded video.

    Steps:
      1. Create isolated session folder
      2. Run MediaPipe pose extraction to JSON frames
      3. Preprocess to windows via GaitDataPreprocessor
      4. Feature engineering (mean/std/min/max)
      5. Load model + predict per window + majority vote
      6. Return structured result

    Parameters
    ----------
    video_path: path to the uploaded video file
    work_dir: base directory for temporary session subfolders
    model_path: path to trained joblib model
    cleanup: whether to delete intermediate session data
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    base_work_dir = Path(work_dir)
    base_work_dir.mkdir(parents=True, exist_ok=True)
    session_id = f"session_{uuid.uuid4().hex[:10]}"
    session_dir = base_work_dir / session_id
    json_dir = session_dir / "mediapipe"
    json_dir.mkdir(parents=True, exist_ok=True)

    # Run pose extraction into session-specific directory
    processor = MediaPipeProcessor(output_dir=str(json_dir))
    success = processor.process_video(str(video_path))
    if not success:
        if cleanup:
            shutil.rmtree(session_dir, ignore_errors=True)
        raise RuntimeError("Pose extraction failed")

    # Preprocess JSON keypoints
    preprocessor = GaitDataPreprocessor()
    processed = preprocessor.process_video_sequence(str(json_dir))
    windows = processed["windows"]
    if windows.shape[0] == 0:
        if cleanup:
            shutil.rmtree(session_dir, ignore_errors=True)
        raise RuntimeError("No windows produced from video")

    features = engineer_features(windows)
    model = load_model(model_path)
    window_preds = model.predict(features)

    # Confidence (approx): fraction of windows agreeing with majority
    voted = majority_vote(window_preds)
    confidence = float(np.mean(window_preds == voted)) if voted is not None else 0.0

    result = {
        "session_id": session_id,
        "predicted_participant": voted,
        "confidence": confidence,
        "num_windows": int(windows.shape[0]),
        "window_predictions": window_preds.tolist(),
    }

    if cleanup:
        shutil.rmtree(session_dir, ignore_errors=True)
    else:
        result["session_artifacts"] = str(session_dir)

    return result


__all__ = ["predict_video_identity", "load_model"]
