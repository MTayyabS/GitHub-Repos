import os
import numpy as np
from tqdm import tqdm

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Path to dataset
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "gesture_data_63")

X = []
y = []

# Loop through each gesture folder
for gesture_label in os.listdir(DATASET_PATH):
    gesture_folder = os.path.join(DATASET_PATH, gesture_label)

    if not os.path.isdir(gesture_folder):
        continue

    for sample_file in tqdm(os.listdir(gesture_folder), desc=f"Loading '{gesture_label}'"):
        if sample_file.endswith(".npy"):
            sample_path = os.path.join(gesture_folder, sample_file)
            sample_data = np.load(sample_path)  # shape (20, 63)

            if sample_data.shape == (20, 63):
                X.append(sample_data.flatten())  # (1260,)
                y.append(gesture_label)

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

# Save for reuse
np.save(os.path.join(PROJECT_ROOT, "data", "X_data.npy"), X)
np.save(os.path.join(PROJECT_ROOT, "data", "y_labels.npy"), y)

print(f"✅ Dataset prepared: {X.shape[0]} samples, {X.shape[1]} features")
