# Virtual Canvas Project

A gesture-recognition-powered virtual drawing application that uses hand tracking and machine learning to enable intuitive drawing on a digital canvas through hand gestures.

## 🎯 Features

- **Hand Gesture Recognition**: Uses MediaPipe for real-time hand tracking and a trained ML model to recognize gestures
- **Virtual Drawing Canvas**: Draw on a digital canvas using hand gestures
- **Multiple Colors**: Switch between 5 different colors for drawing
- **Erasing**: Dedicated eraser mode for cleaning up drawings
- **Gesture-Based Controls**:
  - **'d' gesture**: Enter drawing mode
  - **'e' gesture**: Enter erasing mode
  - **'c' gesture**: Cycle through colors
  - **'x' gesture**: Exit the application
- **Pinch Detection**: Use thumb-to-index finger pinching for precise control
- **Real-time Feedback**: Live webcam feed with gesture visualization

## 📋 Requirements

- Python 3.7+
- Webcam (for hand tracking)
- The following Python packages:
  - `opencv-python` (cv2)
  - `mediapipe`
  - `numpy`
  - `scikit-learn`
  - `joblib`

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/MTayyabS/Virtual-Canvas-Project.git
   cd Virtual-Canvas-Project
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   Or manually install:
   ```bash
   pip install opencv-python mediapipe numpy scikit-learn joblib
   ```

## 🎮 Usage

### Running the Application

1. Ensure your webcam is connected and accessible
2. Run the main application:
   ```bash
   python src/main.py
   ```
3. Allow camera access when prompted
4. Use hand gestures to control the application:
   - Make a pinching gesture (thumb + index finger) to draw
   - Use the 'd' gesture to enable drawing mode
   - Use the 'e' gesture to enable erasing mode
   - Use the 'c' gesture to change colors
   - Use the 'x' gesture to exit

### Key Controls

- **Mouse Movement**: Your index finger position controls the cursor
- **Drawing**: Pinch your thumb and index finger while moving to draw
- **Color Selection**: Use the color boxes at the bottom of the screen or use the 'c' gesture
- **Erasing**: Use the 'e' gesture to toggle eraser mode
- **Exit**: Press 'q' or use the 'x' gesture

## 📁 Project Structure

```
VirtualCanvasProject/
├── data/                          # Data directory
│   ├── X_data.npy                # Feature data for training
│   ├── y_labels.npy              # Labels for training
│   └── gesture_data_63/          # Raw gesture recordings
│       ├── d/                    # Draw gesture samples
│       ├── e/                    # Erase gesture samples
│       ├── p/                    # Pause gesture samples
│       └── x/                    # Exit gesture samples
├── src/
│   └── main.py                   # Main application entry point
├── models/                        # Trained model storage
│   ├── gesture_model_mlp.pkl     # Trained MLP classifier
│   └── label_encoder.pkl         # Label encoder for gestures
├── training/                      # Training scripts
│   ├── collect_data.py           # Script to collect gesture training data
│   ├── clean_data.py             # Data preprocessing and cleaning
│   ├── loading_MLPdata.py        # Load data for MLP training
│   └── train_MLPmodel.py         # Train the gesture recognition model
├── docs/                          # Documentation
│   ├── BasicCode_SimpleGesture.txt    # Simple hover-based approach
│   └── ML-CodeGestures.txt            # ML-based gesture approach
├── deprecated/                    # Legacy code
├── README.md                      # This file
└── .gitignore                     # Git ignore configuration
```

## 🧠 Training the Model

To train a custom gesture recognition model:

1. **Collect Gesture Data**:
   ```bash
   python training/collect_data.py
   ```
   This will record hand gesture samples. Follow the on-screen instructions to record different gestures.

2. **Clean and Prepare Data**:
   ```bash
   python training/clean_data.py
   ```
   This preprocesses the collected data.

3. **Load Data into Training Format**:
   ```bash
   python training/loading_MLPdata.py
   ```
   This formats the data for the ML model.

4. **Train the Model**:
   ```bash
   python training/train_MLPmodel.py
   ```
   This trains an MLP (Multi-Layer Perceptron) classifier on the gesture data and saves it to `models/gesture_model_mlp.pkl`.

## 🔧 Technical Details

### Hand Tracking
- Uses **MediaPipe** for real-time hand detection and 21 hand landmarks
- Tracks hand position with 3D coordinates (x, y, z)
- Supports single-hand tracking

### Gesture Recognition
- Uses a trained **MLP (Multi-Layer Perceptron)** classifier
- Processes 20-frame buffers of hand landmark data
- Confidence threshold of 0.7 for gesture predictions
- Gesture history tracking for stability

### Drawing System
- OpenCV-based canvas rendering
- Support for variable line thickness
- Layered compositing of canvas and webcam feed
- Real-time color switching

## 🎨 Supported Gestures

| Gesture | Action |
|---------|--------|
| `d` | Draw Mode |
| `e` | Erase Mode |
| `c` | Change Color |
| `x` | Exit Application |
| Pinch (Thumb + Index) | Precise control for drawing |

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Add more gesture types
- Improve hand tracking robustness
- Add gesture recording visualization
- Optimize ML model performance
- Implement undo/redo functionality
- Add save canvas to image feature

## 📝 License

This project is open source. Check the repository for license details.

## 👨‍💻 Author

MTayyabS

## 📞 Support

For issues or questions about the project, please open an issue on the GitHub repository.

---

**Note**: This application requires a functional webcam and good lighting conditions for optimal gesture recognition performance.
