import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Load data
X = np.load(os.path.join(PROJECT_ROOT, "data", "X_data.npy"))
y = np.load(os.path.join(PROJECT_ROOT, "data", "y_labels.npy"))

# Encode string labels like 'd', 'e' into integers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Create and train the MLP model
mlp = MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu', solver='adam',
                    max_iter=500, random_state=42, verbose=True)

mlp.fit(X_train, y_train)

# Evaluate
y_pred = mlp.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc:.4f}\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Save model and label encoder
joblib.dump(mlp, os.path.join(PROJECT_ROOT, "models", "gesture_model_mlp.pkl"))
joblib.dump(le, os.path.join(PROJECT_ROOT, "models", "label_encoder.pkl"))
