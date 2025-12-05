import os
import numpy as np
import pandas as pd
from scipy.signal import spectrogram
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf
import matplotlib.pyplot as plt

DATA_DIR = "new_data_sliced"
IMG_SIZE = (64, 64)
FS = 12000  # sampling frequency


# ---------------------------
# LOAD SIGNAL
# ---------------------------
def load_signal(path):
    # Skip header "vibration"
    df = pd.read_csv(path, header=None, skiprows=1)
    arr = df.iloc[:, 0].values.astype(np.float32)
    return arr


# ---------------------------
# SPECTROGRAM
# ---------------------------
def make_spectrogram(signal):
    f, t, Sxx = spectrogram(signal, fs=FS, nperseg=256, noverlap=128)
    Sxx = np.log1p(Sxx)
    Sxx = (Sxx - Sxx.min()) / (Sxx.max() - Sxx.min() + 1e-8)
    Sxx = np.resize(Sxx, IMG_SIZE)
    return Sxx.astype(np.float32)


# ---------------------------
# LOAD DATASET
# ---------------------------
def load_dataset():
    X, y = [], []

    for label, cls in enumerate(["Healthy", "Broken"]):
        folder = os.path.join(DATA_DIR, cls)

        for file in os.listdir(folder):
            if file.endswith(".csv"):
                path = os.path.join(folder, file)
                sig = load_signal(path)
                spec = make_spectrogram(sig)
                X.append(spec)
                y.append(label)

    X = np.array(X)[..., np.newaxis]
    y = np.array(y)

    return X, y


# ---------------------------
#  CNN MODEL 
# ---------------------------
def build_model(input_shape):
    model = models.Sequential([
        layers.Conv2D(16, (3,3), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Dropout(0.30),

        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Dropout(0.40),

        layers.Flatten(),

        layers.Dense(
            64, activation='relu',
            kernel_regularizer=regularizers.l2(0.001)
        ),
        layers.Dropout(0.40),

        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


# ---------------------------
# TRAINING
# ---------------------------
def main():
    print("Loading dataset...")
    X, y = load_dataset()
    print("Dataset:", X.shape, y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = build_model(X_train.shape[1:])
    model.summary()

    # Updated EarlyStopping
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        min_delta=0.0005
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60,
        batch_size=16,
        callbacks=[early_stop]
    )

    # Predict
    preds = (model.predict(X_test) > 0.5).astype(int)

    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Healthy", "Broken"]))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

    model.save("machine_health_model.keras")
    print("\nModel saved as machine_health_model.keras")

    # Plot training curves
    plt.figure(figsize=(8,5))
    plt.plot(history.history['accuracy'], label="Train Accuracy")
    plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
