import os
import pandas as pd
import numpy as np

# Input and output folders
INPUT_DIR = "new_data"              # your original Healthy/Broken folders
OUTPUT_DIR = "new_data_sliced"      # new folder to save sliced files

WINDOW_SIZE = 2048       # number of samples in each slice
STEP_SIZE = 1024         # overlap = 50%


def load_signal(path):
    """Load CSV vibration signal (skip header)."""
    df = pd.read_csv(path, header=None, skiprows=1)
    signal = df.iloc[:, 0].values.astype(np.float32)
    return signal


def slice_signal(signal, window, step):
    """Slice a long vibration signal into multiple windows."""
    slices = []
    for start in range(0, len(signal) - window, step):
        end = start + window
        segment = signal[start:end]
        slices.append(segment)
    return slices


def process_class(class_name):
    """Process all CSVs in a folder (Healthy/Broken)."""
    input_path = os.path.join(INPUT_DIR, class_name)
    output_path = os.path.join(OUTPUT_DIR, class_name)

    os.makedirs(output_path, exist_ok=True)

    files = [f for f in os.listdir(input_path) if f.endswith('.csv')]

    print(f"\nProcessing {class_name} ({len(files)} files)...")

    total_slices = 0

    for file in files:
        file_path = os.path.join(input_path, file)
        signal = load_signal(file_path)

        slices = slice_signal(signal, WINDOW_SIZE, STEP_SIZE)

        # Save each sliced window
        base = file.replace(".csv", "")
        for i, slice_data in enumerate(slices):
            out_file = f"{base}_slice_{i}.csv"
            out_path = os.path.join(output_path, out_file)
            pd.DataFrame(slice_data).to_csv(out_path, index=False, header=False)

        print(f"{file}: {len(slices)} slices")
        total_slices += len(slices)

    print(f"Total slices for {class_name}: {total_slices}")


def main():
    print("Starting slicing process...")

    process_class("Healthy")
    process_class("Broken")

    print("\nSlicing Complete!")
    print(f"New dataset created in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
