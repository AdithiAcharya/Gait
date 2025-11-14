import pandas as pd

csv_path = "C:\\Users\\Admin\\Desktop\\gait-github\\gait_analysis\\videos\\kaggle_dataset\\Participant_1\\Experiment_1\\E1_Alternative_Clothing\\P1_E1T1_ALT.csv"
df = pd.read_csv(csv_path)
print(df.head())  # First 5 rows
print(df.columns)  # Column names