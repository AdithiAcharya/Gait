import pandas as pd
import os
import sys
from pathlib import Path

# Add the project root to the Python path so we can import the core modules
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from usecases.gait_analysis import GaitAnalysisPipeline, create_default_config

# --- Configuration ---
labels_file = 'data/labels.csv'
base_output_dir = 'outputs/json_data'
# ---

print("--- Starting Smarter Batch Pose Estimation ---")

# Read the labels file to get the list of videos
try:
    df = pd.read_csv(labels_file)
    video_paths = df['video_path'].tolist()
    participants = df['participant'].tolist()
    print(f"Found {len(video_paths)} videos to process.")
except FileNotFoundError:
    print(f"!!! ERROR: Could not find the labels file at '{labels_file}'")
    exit()

# Process each video one by one
for i, video_path in enumerate(video_paths):
    print("-" * 50)
    print(f"Processing video {i + 1} of {len(video_paths)}: {video_path}")

    if not os.path.exists(video_path):
        print(f"!!! WARNING: Video file not found, skipping: {video_path}")
        continue

    # Create a unique output directory for this video's JSON files
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    participant_name = participants[i]
    json_output_dir = os.path.join(base_output_dir, participant_name, video_name)

    # Create a config for the pipeline
    config = create_default_config()
    # IMPORTANT: Set the correct output directory for MediaPipe
    config['mediapipe_output_dir'] = json_output_dir

    try:
        # Initialize and run the pipeline for pose detection only
        pipeline = GaitAnalysisPipeline(config)
        pipeline.run_pose_detection_only([video_path])
        print(f">>> Successfully processed. JSON files saved to: {json_output_dir}")
    except Exception as e:
        print(f"!!! ERROR processing {video_path}: {e}")
    except KeyboardInterrupt:
        print("\nBatch processing interrupted by user.")
        exit()

print("-" * 50)
print("🎉 Batch processing complete! 🎉")