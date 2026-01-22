# this script plots the Doppler spectra ('signature' key of a "track") versus time
# it also uses the 'velocity' ket of a "track" as the ground truth measurement, which shows up as a white dotted line in the plot

import numpy as np
import matplotlib.pyplot as plt

def plot_final_spectrogram(filename, object_index=0):
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    target = data[object_index]
    
    # 1. Get the Matrix
    # Shape is (44, 1008) -> (Time, Doppler)
    sig_matrix = target['signature']
    
    # TRANSPOSE IT: We want (Doppler, Time) for the plot
    # Now shape is (1008, 44)
    sig_matrix_t = sig_matrix.T 
    
    # Convert to dB
    spectrogram_db = 20 * np.log10(np.abs(sig_matrix_t) + 1e-9)
    
    # 2. Setup Axes
    num_doppler_bins, num_time_steps = sig_matrix_t.shape
    
    # --- Time Axis (X) ---
    timestamps = target['ts']
    # Use real timestamps to get the ~4.0 second duration
    time_axis = (timestamps - timestamps[0]) / 1000.0
    
    # --- Velocity Axis (Y) ---
    params = target['radar_parameters']
    c = 3e8
    wavelength = c / params['fc']
    # Max Unambiguous Velocity = (wavelength * PRF) / 4
    v_max = (wavelength * params['prf']) / 4
    
    # Create axis centered at 0
    velocity_axis = np.linspace(-v_max, v_max, num_doppler_bins)
    
    # 3. Plot
    plt.figure(figsize=(12, 8))
    
    plt.pcolormesh(time_axis, velocity_axis, spectrogram_db, 
                   cmap='jet', shading='auto')
    
    cbar = plt.colorbar()
    cbar.set_label('Signal Strength (dB)')
    
    # 4. Overlay Ground Truth
    gt_velocity = target['velocity']
    plt.plot(time_axis, gt_velocity, color='white', linewidth=3, linestyle='--', label='Ground Truth')
    
    plt.title(f"Corrected Micro-Doppler Spectrogram\nClass: {target['class_name'].upper()}")
    plt.xlabel('Time (seconds)')
    plt.ylabel('Radial Velocity (m/s)')
    plt.ylim([-30, 30]) # Zoom in to typical car speeds (optional)
    plt.legend()
    plt.grid(True, alpha=0.2, color='white')
    
    plt.show()

if __name__ == "__main__":
    plot_final_spectrogram("moving_target_dataset.npy", object_index=150)