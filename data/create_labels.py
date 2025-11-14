import os
import pandas as pd

# The main directory where the participant data is stored
base_dir = "videos/raw"
output_csv_path = "data/labels.csv"

print("--- Creating Labels File ---")

video_files = []
labels = []
participants = []

# Check if the base directory exists
if not os.path.isdir(base_dir):
    print(f"!!! ERROR: The directory '{base_dir}' was not found.")
    print("Please make sure your participant data is inside the 'videos/raw' folder.")
else:
    # Loop through Participant_1, Participant_2, etc.
    for participant_folder in sorted(os.listdir(base_dir)):
        if participant_folder.startswith("Participant_"):
            participant_path = os.path.join(base_dir, participant_folder)
            
            # The label is the number of the participant (0, 1, 2)
            label = int(participant_folder.split('_')[-1]) - 1

            # Check for subdirectories like 'Experiment_1'
            if os.path.isdir(participant_path):
                for sub_folder in os.listdir(participant_path):
                    sub_path = os.path.join(participant_path, sub_folder)
                    
                    if os.path.isdir(sub_path):
                        # This level might be Experiment or Clothing, doesn't matter
                        for deeper_folder in os.listdir(sub_path):
                            deeper_path = os.path.join(sub_path, deeper_folder)

                            if os.path.isdir(deeper_path):
                                # Find all the .mp4 video files
                                for filename in os.listdir(deeper_path):
                                    if filename.endswith(".mp4"):
                                        full_path = os.path.join(deeper_path, filename)
                                        video_files.append(full_path.replace("\\", "/"))
                                        labels.append(label)
                                        participants.append(participant_folder)

# Create a pandas DataFrame and save it to a CSV file
if video_files:
    df = pd.DataFrame({
        'video_path': video_files,
        'participant': participants,
        'label': labels
    })
    
    # Make sure the 'data' directory exists
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    
    df.to_csv(output_csv_path, index=False)
    print(f"\n>>> SUCCESS: Created '{output_csv_path}' with {len(df)} entries.")
    print("Here is a sample of the data:")
    print(df.head())
else:
    print(f"\n!!! No .mp4 video files were found inside the '{base_dir}' subdirectories. The labels file was not created.")

print("\n--- Script Finished ---")