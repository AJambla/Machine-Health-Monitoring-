import numpy as np
import pandas as pd
from scipy.signal import spectrogram
from tensorflow.keras.models import load_model
import sys

FS = 12000
IMG_SIZE = (64, 64)

def load_signal(path):
    df = pd.read_csv(path, header=None, skiprows=1)
    return df.iloc[:, 0].values.astype(np.float32)

def make_spectrogram(signal):
    f, t, Sxx = spectrogram(signal, fs=FS, nperseg=256, noverlap=128)
    Sxx = np.log1p(Sxx)
    Sxx = (Sxx - Sxx.min()) / (Sxx.max() - Sxx.min() + 1e-8)
    return np.resize(Sxx, IMG_SIZE).astype(np.float32)

model = load_model("machine_health_model.keras")

def predict_file(path):
    sig = load_signal(path)
    spec = make_spectrogram(sig)
    X = spec[np.newaxis, ..., np.newaxis]

    pred = model.predict(X)[0][0]
    label = "Broken" if pred > 0.5 else "Healthy"

    print(f"\nFile: {path}")
    print(f"Prediction: {label} (confidence={pred:.4f})")
    return label

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <csv_file_path>")
        exit()
    predict_file(sys.argv[1])
