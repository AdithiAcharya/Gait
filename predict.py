import pandas as pd
import os
import sys
import numpy as np
from pathlib import Path
import joblib

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from core.gait_data_preprocessing import GaitDataPreprocessor

# --- CONFIGURATION ---
# --- CHANGE THIS TO THE VIDEO YOU WANT TO TEST ---
VIDEO_TO_TEST = "videos/raw/Participant_3/Experiment_1/E1T1/P3_E1T1_90.mp4"
MODEL_PATH = 'outputs/final_optimized_model.joblib'
# ---

print(f"--- Making prediction for: {VIDEO_TO_TEST} ---")

# 1. Load the trained model
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"!!! ERROR: Model not found at {MODEL_PATH}. Please run the tune_and_train_final.py script first.")
    exit()

# 2. Process the new video to get its JSON data
# (This assumes you have already run the batch_process.py script to generate all JSON data)
try:
    participant_name = VIDEO_TO_TEST.split('/')[2]
    video_name = os.path.splitext(os.path.basename(VIDEO_TO_TEST))[0]
    json_path = os.path.join('outputs/json_data', participant_name, video_name, 'mediapipe')
except IndexError:
    print("!!! ERROR: Could not determine the path to the JSON data from the video path.")
    print("Please make sure the VIDEO_TO_TEST path is correct.")
    exit()

if not os.path.isdir(json_path):
    print(f"!!! ERROR: JSON data not found for this video at '{json_path}'.")
    print("Please make sure you have run a script to generate the JSON data for all videos.")
    exit()

# 3. Use the preprocessor to create feature windows from the JSON data
preprocessor = GaitDataPreprocessor()
processed_data = preprocessor.process_video_sequence(json_path)
X_windows = processed_data['windows']

if X_windows.shape[0] == 0:
    print("!!! ERROR: Could not extract any feature windows from the video.")
    exit()

# 4. Engineer the same statistical features we used for training
X_mean = np.mean(X_windows, axis=1)
X_std = np.std(X_windows, axis=1)
X_min = np.min(X_windows, axis=1)
X_max = np.max(X_windows, axis=1)
X_engineered = np.hstack([X_mean, X_std, X_min, X_max])

# 5. Make a prediction for each window
predictions = model.predict(X_engineered)

# 6. Determine the final prediction by majority vote
# (The model predicts the most common result from all the windows)
final_prediction = np.bincount(predictions).argmax()
participant_map = {0: 'Participant 1', 1: 'Participant 2', 2: 'Participant 3'}

print("\n" + "="*40)
print(f">>> FINAL PREDICTION: The model predicts this is {participant_map[final_prediction]}")
print("="*40)