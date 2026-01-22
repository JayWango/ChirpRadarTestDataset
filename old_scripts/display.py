import numpy as np
import pandas as pd
from datetime import datetime

def process_radar_data(filename):
    # Load the dataset (allow_pickle is needed for the dictionaries)
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    
    # List to store our simplified rows
    clean_data_list = []

    for entry in data:
        # 1. Extract Metadata
        obj_id = entry.get('id', 'N/A')
        class_name = entry.get('class_name', 'Unknown')
        
        # 2. Extract Timing (Convert Unix ms to readable string)
        timestamps = entry.get('ts', [])
        if len(timestamps) > 0:
            # Timestamp is likely in milliseconds (e.g. 1.612e12)
            start_date = datetime.fromtimestamp(timestamps[0] / 1000.0)
            readable_date = start_date.strftime('%Y-%m-%d %H:%M:%S')
            duration_sec = (timestamps[-1] - timestamps[0]) / 1000.0
        else:
            readable_date = "Unknown"
            duration_sec = 0

        # 3. Extract Trajectory Summaries (Scalar values from arrays)
        # We take the mean or max to get a "gist" of the movement
        ranges = entry.get('range', [])
        velocities = entry.get('velocity', [])
        snrs = entry.get('snr_db', [])
        
        # Handle cases where arrays might be empty
        min_range = np.min(ranges) if len(ranges) > 0 else 0
        max_range = np.max(ranges) if len(ranges) > 0 else 0
        avg_velocity = np.mean(velocities) if len(velocities) > 0 else 0
        peak_snr = np.max(snrs) if len(snrs) > 0 else 0

        # 4. Extract Hardware Info
        params = entry.get('radar_parameters', {})
        frequency_ghz = params.get('fc', 0) / 1e9 # Convert Hz to GHz

        # 5. Build the Clean Row
        clean_data_list.append({
            'ID': obj_id,
            'Class': class_name,
            'Date': readable_date,
            'Duration (s)': round(duration_sec, 2),
            'Min Range (m)': round(min_range, 2),
            'Max Range (m)': round(max_range, 2),
            'Avg Velocity (m/s)': round(avg_velocity, 2),
            'Peak Signal (dB)': round(peak_snr, 1),
            'Freq (GHz)': round(frequency_ghz, 1),
            'Raw Data Shape': entry['signature'].shape
        })

    # Convert to Pandas DataFrame for easy reading
    df = pd.DataFrame(clean_data_list)
    return df

# --- Usage ---
filename = "moving_target_dataset.npy"

# Create the readable table
df = process_radar_data(filename)

# 1. Show the first 5 rows
print("--- Data Preview ---")
print(df.head())

# 2. Show statistics regarding the classes found
print("\n--- Object Counts ---")
print(df['Class'].value_counts())

# 3. Example: Filter for fast objects only (> 10 m/s)
fast_objects = df[df['Avg Velocity (m/s)'] > 10]
print(f"\n--- Found {len(fast_objects)} Fast Objects ---")