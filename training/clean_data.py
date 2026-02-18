import os
import numpy as np

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "gesture_data_63")
BAD_FILES = []

print("[INFO] Cleaning malformed files...")

for label in os.listdir(DATA_DIR):
    gesture_dir = os.path.join(DATA_DIR, label)
    for file in os.listdir(gesture_dir):
        file_path = os.path.join(gesture_dir, file)
        try:
            data = np.load(file_path)
            if data.shape != (20, 63):
                print(f"[WARN] Invalid shape {data.shape} in {file_path}. Deleting...")
                os.remove(file_path)
                BAD_FILES.append(file_path)
        except Exception as e:
            print(f"[ERROR] Could not read {file_path}: {e}")
            os.remove(file_path)
            BAD_FILES.append(file_path)

print(f"\n✅ Cleaning complete. Removed {len(BAD_FILES)} bad files.")
