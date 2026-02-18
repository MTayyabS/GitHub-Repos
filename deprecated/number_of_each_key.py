import os

# Path to the base data folder
DATA_DIR = "gesture_data_63"
gesture = "e"

# Path to the subfolder for gesture 'd'
gesture_path = os.path.join(DATA_DIR, gesture)

# Count all .npy files in the 'd' folder
num_samples = len([f for f in os.listdir(gesture_path) if f.endswith(".npy")])

print(f"Number of saved samples for gesture '{gesture}': {num_samples}")
