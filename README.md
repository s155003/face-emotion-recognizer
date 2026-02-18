# Face Emotion Recognizer — Deep Learning & Computer Vision

A Python deep learning project that trains a Convolutional Neural Network to classify facial expressions into 7 emotion categories in real time. After training, the model launches a live webcam feed using OpenCV, detects faces frame by frame, and overlays the predicted emotion and confidence score directly onto the video stream. The project automatically uses the real FER2013 dataset if available, and falls back to synthetic data otherwise.

---

## Emotions Detected

| Emotion | Color Code |
|---|---|
| Angry | Red |
| Disgust | Brown |
| Fear | Purple |
| Happy | Green |
| Neutral | Gray |
| Sad | Blue |
| Surprise | Orange |

---

## How It Works

### 1. Data Loading
The script first looks for `fer2013.csv` in the same directory. If found, it loads the real FER2013 dataset — 35,887 labeled grayscale face images at 48x48 pixels. If not found, it generates synthetic grayscale image data with brightness, contrast, and edge patterns modeled after each emotion class.

### 2. Data Augmentation
Training images are augmented in real time using:
- Random rotation up to 10 degrees
- Horizontal flipping
- Width and height shifts
- Zoom variation
- Brightness adjustment

This prevents overfitting and helps the model generalize to different faces, lighting conditions, and angles.

### 3. CNN Architecture
The model is a deep convolutional network with the following structure:

```
Input (48x48x1 grayscale)
  → Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
  → Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
  → Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.35)
  → Flatten
  → Dense(256) → BatchNorm → Dropout(0.5)
  → Dense(128) → Dropout(0.3)
  → Dense(7, softmax)
```

Batch normalization stabilizes training. Dropout prevents overfitting. The softmax output layer produces a probability distribution across all 7 emotion classes.

### 4. Training Callbacks
Three callbacks run during training:
- **ReduceLROnPlateau** — halves the learning rate when validation loss plateaus
- **EarlyStopping** — stops training when validation accuracy stops improving and restores the best weights
- **ModelCheckpoint** — saves the best model to `best_emotion_model.keras`

### 5. Live Webcam Mode
After training, the webcam launches automatically using OpenCV. Each frame is processed as follows:
1. Frame converted to grayscale
2. Haar Cascade face detector identifies face regions
3. Each face cropped, resized to 48x48, normalized
4. Fed through the trained CNN
5. Predicted emotion and confidence overlaid on the frame
6. Live probability bars for all 7 emotions rendered beside each face
7. A 30-frame rolling emotion history is tracked

When you press Q to quit, a session summary prints showing the percentage breakdown of all detected emotions.

---

## Output Charts

Five charts are generated and saved after training:

| File | Contents |
|---|---|
| `training_history.png` | Accuracy and loss curves across epochs |
| `confusion_matrix.png` | Predicted vs actual emotion heatmap |
| `per_class_accuracy.png` | Accuracy bar chart broken down by emotion |
| `sample_predictions.png` | 20 test images with predicted and actual labels |
| `confidence_distributions.png` | Confidence histogram per emotion class |
| `single_prediction.png` | Single sample prediction with probability bars |

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
opencv-python
```

Install all dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow opencv-python
```

---

## Usage

```bash
python face_emotion_recognizer.py
```

The script will train the model, evaluate it, generate all charts, and then automatically launch the webcam. Press **Q** to quit the webcam.

---

## Using the Real FER2013 Dataset

For accurate real-world predictions, download the FER2013 dataset:

1. Go to [https://www.kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Download `fer2013.csv`
3. Place it in the same folder as `face_emotion_recognizer.py`
4. Run the script — it will detect and load the file automatically

The real dataset contains 35,887 labeled face images and will produce significantly better live webcam predictions than the synthetic fallback data.

---

## Predicting on a Single Image

```python
img = cv2.imread("face.jpg", cv2.IMREAD_GRAYSCALE)
predict_emotion(model, img)
```

Output:

```
========================================
  EMOTION PREDICTION
========================================
  Predicted: Happy (89.4%)

  All emotions:
  Angry       1.2%  #
  Disgust     0.4%
  Fear        0.8%
  Happy      89.4%  ########################### <-- predicted
  Neutral     5.1%  #
  Sad         1.7%
  Surprise    1.4%
========================================
```

---

## Configuration

```python
IMG_SIZE    = 48    # Input image size (matches FER2013)
NUM_CLASSES = 7     # Number of emotion categories
BATCH_SIZE  = 64    # Training batch size
EPOCHS      = 50    # Maximum training epochs (early stopping applies)
RANDOM_SEED = 42    # Reproducibility
```

---

## Example Terminal Output

```
Checking for fer2013.csv dataset...
fer2013.csv not found. Generating synthetic grayscale face data...
Generated 3500 synthetic samples across 7 emotion classes

Train: 2800 | Test: 700

Training for up to 50 epochs with early stopping...
Epoch 1/50 — loss: 1.9412 — accuracy: 0.1923 — val_accuracy: 0.2014
...
Epoch 23/50 — loss: 0.8231 — accuracy: 0.7214 — val_accuracy: 0.6891
Early stopping triggered. Restoring best weights.

=============================================
  FINAL RESULTS
=============================================
  Test Accuracy: 68.91%
  Test Loss:     0.8714

Launching webcam — Press Q to quit
```

---

## Webcam Tips

- Make sure your face is well lit — poor lighting significantly reduces detection accuracy
- Face the camera straight on for the most reliable face detection
- The Haar Cascade detector works best at close to medium distances from the camera
- For best results, use the FER2013 dataset for training before running live mode

---

## Extending the Project

- **Use a pretrained backbone** — replace the custom CNN with MobileNetV2 or EfficientNet pretrained on ImageNet for better accuracy without training from scratch
- **Add multiple face tracking** — the webcam mode already handles multiple faces simultaneously
- **Save session recordings** — use `cv2.VideoWriter` to save the annotated webcam stream to a video file
- **Build a mood dashboard** — log emotion history over time and visualize trends across sessions
- **Deploy as a web app** — use Flask and WebSockets to stream webcam frames to a browser interface
