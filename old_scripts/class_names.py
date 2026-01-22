import numpy as np

filename = "moving_target_dataset.npy"
dataset = np.load(filename, allow_pickle=True)
print(f"Length of dataset: {len(dataset)}")

for i in range(len(dataset)):
    print(f"index {i}: {dataset[i]['class_name']}")