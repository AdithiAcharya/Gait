import kagglehub
import shutil
import os

# Download latest version
path = kagglehub.dataset_download("salmon1/demo-gait-video")
print("Path to dataset files:", path)

# Copy Participant_1, Participant_2, Participant_3 from kaggle_dataset to raw
raw_dir = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(raw_dir, exist_ok=True)

for participant in ["Participant_1", "Participant_2", "Participant_3"]:
	src = os.path.join(path, participant)
	dst = os.path.join(raw_dir, participant)
	if os.path.exists(src):
		shutil.copytree(src, dst, dirs_exist_ok=True)
		print(f"Moved {participant} to {raw_dir}")
	else:
		print(f"{participant} not found in {path}")