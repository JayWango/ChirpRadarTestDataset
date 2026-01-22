# Range-Doppler Map Visualization Script
# Plots range-Doppler information from the moving_target_dataset.npy

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

def explore_data_structure(filename, index=0):
    """Explore the structure of the dataset to understand available data."""
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    
    print(f"\nDataset contains {len(data)} tracks")
    print(f"\nExploring track index {index}:")
    
    target = data[index]
    
    for key, value in target.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: ndarray, shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, dict):
            print(f"  {key}: dict with keys {list(value.keys())}")
        else:
            print(f"  {key}: {type(value).__name__} = {value}")
    
    return data


def plot_range_doppler_map(filename, object_index=0, frame_index=None):
    """
    Plot a Range-Doppler map for a given track.
    
    Since the dataset stores Doppler spectra per track (with range as a scalar),
    this creates a visualization showing:
    1. The Doppler spectrum at a specific frame (or averaged)
    2. Range information overlaid
    """
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    target = data[object_index]
    
    # Extract data
    sig_matrix = target['signature']  # Shape: (num_frames, num_doppler_bins)
    timestamps = target['ts']
    ranges = target['range']  # Range per frame
    velocities = target['velocity']  # Measured velocity per frame
    params = target['radar_parameters']
    class_name = target['class_name']
    
    print(f"\nTrack Info:")
    print(f"  Class: {class_name}")
    print(f"  Signature shape: {sig_matrix.shape}")
    print(f"  Range values shape: {np.array(ranges).shape}")
    print(f"  Range: {np.min(ranges):.2f} - {np.max(ranges):.2f} m")
    print(f"  Radar Parameters: {params}")
    
    # Calculate velocity axis
    c = 3e8
    wavelength = c / params['fc']
    v_max = (wavelength * params['prf']) / 4
    num_doppler_bins = sig_matrix.shape[1]
    velocity_axis = np.linspace(-v_max, v_max, num_doppler_bins)
    
    # Calculate range axis parameters
    range_res = c / (2 * params['bw'])  # Range resolution
    max_range = range_res * params['num_range_bins']
    
    print(f"\nDerived Parameters:")
    print(f"  Wavelength: {wavelength*1000:.2f} mm")
    print(f"  Max unambiguous velocity: {v_max:.2f} m/s")
    print(f"  Range resolution: {range_res:.3f} m")
    print(f"  Max range: {max_range:.2f} m")
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Range-Doppler Analysis - Track {object_index} ({class_name.upper()})', 
                 fontsize=14, fontweight='bold')
    
    # --- Plot 1: Range vs Velocity (Line graph) , which differs from plot 4 which is a synthetic Range-Doppler map ---
    ax1 = axes[0, 0]
    if frame_index is None:
        frame_index = len(sig_matrix) // 2
    
    # Plot Range vs Velocity trajectory
    ax1.plot(velocities, ranges, 'b-', linewidth=1.5, alpha=0.7)
    scatter1 = ax1.scatter(velocities, ranges, c=np.arange(len(velocities)), 
                           cmap='viridis', s=40, zorder=5)
    ax1.scatter(velocities[0], ranges[0], c='lime', s=100, marker='o', 
                edgecolors='black', linewidths=2, zorder=6, label='Start')
    ax1.scatter(velocities[-1], ranges[-1], c='red', s=100, marker='s', 
                edgecolors='black', linewidths=2, zorder=6, label='End')
    ax1.set_xlabel('Velocity (m/s)')
    ax1.set_ylabel('Range (m)')
    ax1.set_title(f'Range vs Velocity\n({len(velocities)} frames)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    cbar1 = plt.colorbar(scatter1, ax=ax1)
    cbar1.set_label('Frame Index')
    
    # --- Plot 2: Doppler-Time Spectrogram ---
    ax2 = axes[0, 1]
    sig_matrix_t = sig_matrix.T
    spectrogram_db = 20 * np.log10(np.abs(sig_matrix_t) + 1e-9)
    time_axis = (timestamps - timestamps[0]) / 1000.0
    
    im2 = ax2.pcolormesh(time_axis, velocity_axis, spectrogram_db, 
                          cmap='viridis', shading='auto')
    ax2.plot(time_axis, velocities, 'w--', linewidth=2, label='Measured Velocity')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.set_title('Doppler vs Time (Micro-Doppler Signature)')
    ax2.legend(loc='upper right')
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Magnitude (dB)')
    
    # --- Plot 3: Range vs Time ---
    ax3 = axes[1, 0]
    ax3.plot(time_axis, ranges, 'g-', linewidth=2, marker='o', markersize=3)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Range (m)')
    ax3.set_title('Range vs Time')
    ax3.grid(True, alpha=0.3)
    
    # Add velocity color coding
    scatter = ax3.scatter(time_axis, ranges, c=velocities, cmap='coolwarm', 
                          s=30, zorder=5)
    cbar3 = plt.colorbar(scatter, ax=ax3)
    cbar3.set_label('Velocity (m/s)')
    
    # --- Plot 4: Synthetic Range-Doppler Map ---
    ax4 = axes[1, 1]
    
    # Create a synthetic Range-Doppler map by binning the data
    # This represents where the target was detected in Range-Doppler space
    range_bins = np.linspace(np.min(ranges) - 2, np.max(ranges) + 2, 50)
    
    # Average spectrum weighted by range
    rd_map = np.zeros((len(range_bins) - 1, num_doppler_bins))
    
    for i in range(len(sig_matrix)):
        range_idx = np.digitize(ranges[i], range_bins) - 1
        if 0 <= range_idx < len(range_bins) - 1:
            rd_map[range_idx] += np.abs(sig_matrix[i])
    
    rd_map_db = 20 * np.log10(rd_map + 1e-9)
    range_centers = (range_bins[:-1] + range_bins[1:]) / 2
    
    im4 = ax4.pcolormesh(velocity_axis, range_centers, rd_map_db, 
                          cmap='jet', shading='auto')
    ax4.set_xlabel('Velocity (m/s)')
    ax4.set_ylabel('Range (m)')
    ax4.set_title('Accumulated Range-Doppler Map')
    cbar4 = plt.colorbar(im4, ax=ax4)
    cbar4.set_label('Magnitude (dB)')
    
    # Overlay track trajectory
    ax4.plot(velocities, ranges, 'w-', linewidth=1.5, alpha=0.7, label='Track Trajectory')
    ax4.scatter(velocities[0], ranges[0], c='lime', s=100, marker='o', 
                edgecolors='white', linewidths=2, zorder=5, label='Start')
    ax4.scatter(velocities[-1], ranges[-1], c='red', s=100, marker='s', 
                edgecolors='white', linewidths=2, zorder=5, label='End')
    ax4.legend(loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
    return data, target


def plot_single_frame_rd(filename, object_index=0, frame_index=0):
    """
    Plot a single-frame Range-Doppler style visualization.
    Shows Doppler spectrum with range annotation.
    """
    data = np.load(filename, allow_pickle=True)
    target = data[object_index]
    
    sig_matrix = target['signature']
    params = target['radar_parameters']
    ranges = target['range']
    velocities = target['velocity']
    class_name = target['class_name']
    snr_db = target['snr_db']
    
    # Velocity axis
    c = 3e8
    wavelength = c / params['fc']
    v_max = (wavelength * params['prf']) / 4
    num_doppler_bins = sig_matrix.shape[1]
    velocity_axis = np.linspace(-v_max, v_max, num_doppler_bins)
    
    # Get spectrum for the frame
    spectrum = np.abs(sig_matrix[frame_index])
    spectrum_db = 20 * np.log10(spectrum + 1e-9)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot spectrum
    ax.fill_between(velocity_axis, spectrum_db, spectrum_db.min(), 
                    alpha=0.3, color='steelblue')
    ax.plot(velocity_axis, spectrum_db, 'b-', linewidth=1.5, label='Doppler Spectrum')
    
    # Mark the detected velocity
    ax.axvline(x=velocities[frame_index], color='red', linestyle='--', 
               linewidth=2, label=f'Detected: v={velocities[frame_index]:.2f} m/s')
    
    # Add annotations
    ax.set_xlabel('Velocity (m/s)', fontsize=12)
    ax.set_ylabel('Magnitude (dB)', fontsize=12)
    ax.set_title(f'Doppler Spectrum - Frame {frame_index}/{len(sig_matrix)-1}\n'
                 f'Class: {class_name.upper()} | Range: {ranges[frame_index]:.2f} m | '
                 f'SNR: {snr_db[frame_index]:.1f} dB', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-v_max, v_max])
    
    # Add text box with info
    info_text = (f"Radar Parameters:\n"
                 f"  fc = {params['fc']/1e9:.1f} GHz\n"
                 f"  BW = {params['bw']/1e6:.1f} MHz\n"
                 f"  PRF = {params['prf']:.0f} Hz\n"
                 f"  λ = {wavelength*1000:.2f} mm\n"
                 f"  v_max = ±{v_max:.1f} m/s")
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()


def list_tracks_by_class(filename):
    """List all tracks grouped by class name."""
    data = np.load(filename, allow_pickle=True)
    
    class_dict = {}
    for i, track in enumerate(data):
        cls = track['class_name']
        if cls not in class_dict:
            class_dict[cls] = []
        class_dict[cls].append(i)
    
    print(f"\nDataset contains {len(data)} tracks across {len(class_dict)} classes:\n")
    for cls, indices in sorted(class_dict.items()):
        print(f"  {cls}: {len(indices)} tracks (indices: {indices[:5]}{'...' if len(indices) > 5 else ''})")
    
    return class_dict


if __name__ == "__main__":
    filename = "moving_target_dataset.npy"
    
    # First, explore the data structure
    print("=" * 60)
    print("EXPLORING DATA STRUCTURE")
    print("=" * 60)
    data = explore_data_structure(filename, index=0)
    
    # List available classes
    print("\n" + "=" * 60)
    print("AVAILABLE CLASSES")
    print("=" * 60)
    class_dict = list_tracks_by_class(filename)
    
    # Plot Range-Doppler analysis for a specific track
    print("\n" + "=" * 60)
    print("PLOTTING RANGE-DOPPLER ANALYSIS")
    print("=" * 60)
    
    # IMPORTANT: Change object_index to explore different tracks
    object_index = 0  
    plot_range_doppler_map(filename, object_index=object_index)
    
    # Optionally plot a single frame
    # plot_single_frame_rd(filename, object_index=150, frame_index=20)
