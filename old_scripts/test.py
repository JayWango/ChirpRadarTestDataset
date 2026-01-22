import numpy as np

# Load data
filename = "moving_target_dataset.npy"
dataset = np.load(filename, allow_pickle=True)
print(f"Length of dataset: {len(dataset)}")

# Grab the first object
target = dataset[0]

# --- 1. Get Raw Complex Data ---
raw_iq_matrix = target['signature']
print(f"Raw Data Shape: {raw_iq_matrix.shape}")
print(f"Sample Complex Value: {raw_iq_matrix[0,0]}")

# --- 2. Get Ground Truth ---
true_label = target['class_name']
true_velocity = target['velocity'] # Array of velocity over time
true_range = target['range']       # Array of range over time

print(f"Class: {true_label}")
print(f"Avg Ground Truth Velocity: {np.mean(true_velocity):.2f} m/s")