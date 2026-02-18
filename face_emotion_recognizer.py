import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import warnings
warnings.filterwarnings("ignore")


IMG_SIZE    = 48
NUM_CLASSES = 7
BATCH_SIZE  = 64
EPOCHS      = 50
RANDOM_SEED = 42

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
EMOTION_COLORS = {
    "Angry":    "#d62728",
    "Disgust":  "#8c564b",
    "Fear":     "#9467bd",
    "Happy":    "#2ca02c",
    "Neutral":  "#7f7f7f",
    "Sad":      "#1f77b4",
    "Surprise": "#ff7f0e",
}


def generate_synthetic_data(n_per_class=500):
    np.random.seed(RANDOM_SEED)
    X, y = [], []

    emotion_patterns = {
        "Angry":    {"brightness": 0.45, "contrast": 1.3, "edge_strength": 0.8},
        "Disgust":  {"brightness": 0.40, "contrast": 1.1, "edge_strength": 0.6},
        "Fear":     {"brightness": 0.35, "contrast": 0.9, "edge_strength": 0.7},
        "Happy":    {"brightness": 0.65, "contrast": 1.2, "edge_strength": 0.5},
        "Neutral":  {"brightness": 0.50, "contrast": 1.0, "edge_strength": 0.4},
        "Sad":      {"brightness": 0.38, "contrast": 0.8, "edge_strength": 0.3},
        "Surprise": {"brightness": 0.70, "contrast": 1.4, "edge_strength": 0.9},
    }

    for label, (emotion, params) in enumerate(emotion_patterns.items()):
        for _ in range(n_per_class):
            img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            base = np.random.normal(params["brightness"], 0.1, (IMG_SIZE, IMG_SIZE))
            img += base
            noise = np.random.normal(0, 0.05, (IMG_SIZE, IMG_SIZE))
            img += noise
            cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
            for i in range(IMG_SIZE):
                for j in range(IMG_SIZE):
                    dist = np.sqrt((i - cy)**2 + (j - cx)**2)
                    img[i, j] *= (1 - 0.3 * dist / (IMG_SIZE / 2))
            if params["edge_strength"] > 0.5:
                edge_noise = np.random.normal(0, params["edge_strength"] * 0.1, (IMG_SIZE, IMG_SIZE))
                img += edge_noise
            img = np.clip(img * params["contrast"], 0, 1)
            img += np.random.normal(0, 0.02, (IMG_SIZE, IMG_SIZE))
            img = np.clip(img, 0, 1)
            X.append(img)
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


def try_load_fer2013():
    try:
        df = pd.read_csv("fer2013.csv")
        print("Loaded fer2013.csv dataset")
        pixels = df["pixels"].apply(lambda x: np.array(x.split(), dtype=np.float32) / 255.0)
        X = np.stack(pixels.values).reshape(-1, IMG_SIZE, IMG_SIZE)
        y = df["emotion"].values
        return X, y, True
    except FileNotFoundError:
        return None, None, False


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.35),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def get_callbacks():
    return [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4,
                                     min_lr=1e-7, verbose=1),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                 restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint("best_emotion_model.keras", monitor="val_accuracy",
                                   save_best_only=True, verbose=0),
    ]


def plot_training(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Emotion Recognition CNN", fontsize=14, fontweight="bold")

    ax1.plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2)
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"],     label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss",   linewidth=2)
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title("Confusion Matrix — Emotion Recognition", fontsize=14, fontweight="bold")
    plt.ylabel("Actual Emotion")
    plt.xlabel("Predicted Emotion")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_per_class_accuracy(y_true, y_pred):
    cm      = confusion_matrix(y_true, y_pred)
    per_cls = cm.diagonal() / cm.sum(axis=1)
    colors  = [EMOTION_COLORS[e] for e in EMOTIONS]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(EMOTIONS, per_cls, color=colors, alpha=0.85)
    plt.axhline(per_cls.mean(), color="black", linestyle="--",
                linewidth=1.5, label=f"Mean: {per_cls.mean():.2f}")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy by Emotion", fontsize=13, fontweight="bold")
    plt.ylim(0, 1.1)
    plt.legend()
    for bar, val in zip(bars, per_cls):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("per_class_accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_sample_predictions(X_test, y_true, y_pred, y_probs, n=20):
    indices = np.random.choice(len(X_test), n, replace=False)
    fig, axes = plt.subplots(4, 5, figsize=(18, 14))
    fig.suptitle("Sample Predictions", fontsize=14, fontweight="bold")

    for ax, idx in zip(axes.flatten(), indices):
        ax.imshow(X_test[idx].squeeze(), cmap="gray")
        ax.axis("off")
        true_label = EMOTIONS[y_true[idx]]
        pred_label = EMOTIONS[y_pred[idx]]
        conf       = y_probs[idx][y_pred[idx]] * 100
        color      = "green" if true_label == pred_label else "red"
        ax.set_title(f"T: {true_label}\nP: {pred_label} ({conf:.0f}%)",
                     fontsize=7, color=color)

    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_emotion_confidence(y_probs, y_true):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("Confidence Distribution per Emotion", fontsize=14, fontweight="bold")

    for i, (emotion, ax) in enumerate(zip(EMOTIONS, axes.flatten())):
        mask = y_true == i
        if mask.sum() == 0:
            ax.axis("off")
            continue
        confidences = y_probs[mask, i]
        ax.hist(confidences, bins=20, color=EMOTION_COLORS[emotion], alpha=0.8, edgecolor="white")
        ax.set_title(emotion)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Count")
        ax.axvline(confidences.mean(), color="black", linestyle="--",
                   linewidth=1.5, label=f"Mean: {confidences.mean():.2f}")
        ax.legend(fontsize=8)

    axes.flatten()[-1].axis("off")
    plt.tight_layout()
    plt.savefig("confidence_distributions.png", dpi=150, bbox_inches="tight")
    plt.show()


def predict_emotion(model, image_array):
    if image_array.shape != (IMG_SIZE, IMG_SIZE):
        image_array = cv2.resize(image_array, (IMG_SIZE, IMG_SIZE))
    if image_array.max() > 1.0:
        image_array = image_array / 255.0

    img_input = image_array.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    probs     = model.predict(img_input, verbose=0)[0]
    pred_idx  = np.argmax(probs)

    print(f"\n{'='*40}")
    print(f"  EMOTION PREDICTION")
    print(f"{'='*40}")
    print(f"  Predicted: {EMOTIONS[pred_idx]} ({probs[pred_idx]*100:.1f}%)")
    print(f"\n  All emotions:")
    for i, (emotion, prob) in enumerate(zip(EMOTIONS, probs)):
        bar    = "#" * int(prob * 30)
        marker = " <-- predicted" if i == pred_idx else ""
        print(f"  {emotion:<10} {prob*100:5.1f}%  {bar}{marker}")
    print(f"{'='*40}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image_array, cmap="gray")
    plt.axis("off")
    plt.title(f"Predicted: {EMOTIONS[pred_idx]}\n{probs[pred_idx]*100:.1f}% confidence")
    plt.subplot(1, 2, 2)
    colors = [EMOTION_COLORS[e] for e in EMOTIONS]
    plt.barh(EMOTIONS, probs * 100, color=colors, alpha=0.85)
    plt.xlabel("Confidence (%)")
    plt.title("Emotion Probabilities")
    plt.tight_layout()
    plt.savefig("single_prediction.png", dpi=150, bbox_inches="tight")
    plt.show()

    return EMOTIONS[pred_idx], probs


def run_webcam(model):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam. Check that your camera is connected and not in use.")
        return

    print("\nWebcam started. Press Q to quit.")
    print("Make sure your face is visible and well lit for best results.")

    emotion_history = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            face        = gray[y:y+h, x:x+w]
            face        = cv2.resize(face, (IMG_SIZE, IMG_SIZE)) / 255.0
            face_input  = face.reshape(1, IMG_SIZE, IMG_SIZE, 1)
            probs       = model.predict(face_input, verbose=0)[0]
            pred_idx    = np.argmax(probs)
            emotion     = EMOTIONS[pred_idx]
            conf        = probs[pred_idx] * 100

            emotion_history.append(emotion)
            if len(emotion_history) > 30:
                emotion_history.pop(0)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            label = f"{emotion} ({conf:.0f}%)"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            bar_x      = x + w + 10
            bar_width  = 120
            bar_height = 12
            for i, (emo, prob) in enumerate(zip(EMOTIONS, probs)):
                bar_y    = y + i * (bar_height + 4)
                filled   = int(prob * bar_width)
                color_hex = EMOTION_COLORS[emo].lstrip("#")
                r, g, b  = tuple(int(color_hex[j:j+2], 16) for j in (0, 2, 4))
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + filled, bar_y + bar_height), (b, g, r), -1)
                cv2.putText(frame, f"{emo[:3]} {prob*100:.0f}%",
                            (bar_x + bar_width + 5, bar_y + bar_height - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        face_count = len(faces)
        cv2.putText(frame, f"Faces detected: {face_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Face Emotion Recognizer", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if emotion_history:
        from collections import Counter
        counts = Counter(emotion_history)
        print("\nEmotion summary from this session:")
        for emo, count in counts.most_common():
            pct = count / len(emotion_history) * 100
            print(f"  {emo:<10} {pct:.1f}%")


print("Checking for fer2013.csv dataset...")
X, y, loaded_real = try_load_fer2013()

if not loaded_real:
    print("fer2013.csv not found. Generating synthetic grayscale face data...")
    X, y = generate_synthetic_data(n_per_class=500)
    print(f"Generated {len(X)} synthetic samples across {NUM_CLASSES} emotion classes")
else:
    print(f"Loaded {len(X)} real samples")

X     = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y_cat = to_categorical(y, NUM_CLASSES)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
print(f"Classes: {EMOTIONS}")

datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    brightness_range=[0.8, 1.2]
)
datagen.fit(X_train)

model = build_cnn()
model.summary()

print(f"\nTraining for up to {EPOCHS} epochs with early stopping...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_test, y_test),
    callbacks=get_callbacks(),
    verbose=1
)

print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n{'='*45}")
print(f"  FINAL RESULTS")
print(f"{'='*45}")
print(f"  Test Accuracy: {test_acc*100:.2f}%")
print(f"  Test Loss:     {test_loss:.4f}")

y_probs = model.predict(X_test, verbose=0)
y_pred  = np.argmax(y_probs, axis=1)
y_true  = np.argmax(y_test,  axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=EMOTIONS))

plot_training(history)
plot_confusion_matrix(y_true, y_pred)
plot_per_class_accuracy(y_true, y_pred)
plot_sample_predictions(X_test, y_true, y_pred, y_probs)
plot_emotion_confidence(y_probs, y_true)

sample_idx = np.random.randint(0, len(X_test))
sample_img = X_test[sample_idx].squeeze()
predict_emotion(model, sample_img)

model.save("emotion_model.keras")
print("\nModel saved as emotion_model.keras")
print("Charts saved: training_history.png, confusion_matrix.png, per_class_accuracy.png")
print("              sample_predictions.png, confidence_distributions.png, single_prediction.png")

print("\n" + "="*50)
print("  LAUNCHING WEBCAM — Press Q to quit")
print("="*50)
run_webcam(model)
