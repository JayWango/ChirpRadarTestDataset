# Point Cloud Visualization Script
# Visualizes Kalman-filtered x, y, z positions from the radar dataset and calculates centroids for each track

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
from matplotlib import cm

def plot_track_point_cloud(filename, object_index=0):
    """
    Plot the 3D point cloud trajectory of a single track.
    
    Args:
        filename: Path to the dataset
        object_index: Track index to visualize
    """
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    track = data[object_index]
    
    # Extract Kalman-filtered positions
    x = np.array(track['x'])
    y = np.array(track['y'])
    z = np.array(track['z'])
    timestamps = track['ts']
    class_name = track['class_name']
    
    num_frames = len(x)
    
    # Calculate centroid
    centroid_x = np.mean(x)
    centroid_y = np.mean(y)
    centroid_z = np.mean(z)
    
    print(f"\nTrack {object_index} Info:")
    print(f"  Class: {class_name}")
    print(f"  Number of frames: {num_frames}")
    print(f"  X range: {x.min():.2f} to {x.max():.2f} m")
    print(f"  Y range: {y.min():.2f} to {y.max():.2f} m")
    print(f"  Z range: {z.min():.2f} to {z.max():.2f} m")
    print(f"\n  Centroid: ({centroid_x:.2f}, {centroid_y:.2f}, {centroid_z:.2f}) m")
    
    # Create time-based colors (early = blue, late = red)
    time_normalized = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])
    
    # Create figure with single 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection='3d')
    
    # 3D Point Cloud
    scatter = ax.scatter(x, y, z, c=time_normalized, cmap='coolwarm', 
                         s=50, alpha=0.8, edgecolors='black', linewidths=0.5)
    
    # Plot centroid
    ax.scatter([centroid_x], [centroid_y], [centroid_z], 
               c='lime', s=200, marker='*', edgecolors='black', 
               linewidths=2, label='Centroid', zorder=10)
    
    # Connect points with trajectory line
    ax.plot(x, y, z, 'k-', alpha=0.3, linewidth=1)
    
    # Mark start and end
    ax.scatter([x[0]], [y[0]], [z[0]], c='blue', s=100, marker='o', 
               edgecolors='white', linewidths=2, label='Start', zorder=5)
    ax.scatter([x[-1]], [y[-1]], [z[-1]], c='red', s=100, marker='s', 
               edgecolors='white', linewidths=2, label='End', zorder=5)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Point Cloud - Track {object_index} ({class_name.upper()})\n'
                 f'{num_frames} frames | Centroid: ({centroid_x:.2f}, {centroid_y:.2f}, {centroid_z:.2f}) m',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper left')
    
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('Normalized Time')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'centroid': (centroid_x, centroid_y, centroid_z),
        'num_frames': num_frames,
        'class_name': class_name
    }


def calculate_all_centroids(filename):
    """
    Calculate centroids for all tracks in the dataset.
    
    Args:
        filename: Path to the dataset
        
    Returns:
        List of centroid dictionaries for each track
    """
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    
    centroids = []
    
    for i, track in enumerate(data):
        x = np.array(track['x'])
        y = np.array(track['y'])
        z = np.array(track['z'])
        
        centroid = {
            'track_index': i,
            'class_name': track['class_name'],
            'num_frames': len(x),
            'centroid_x': np.mean(x),
            'centroid_y': np.mean(y),
            'centroid_z': np.mean(z),
            'x_std': np.std(x),
            'y_std': np.std(y),
            'z_std': np.std(z)
        }
        centroids.append(centroid)
    
    print(f"\nCalculated centroids for {len(centroids)} tracks")
    
    return centroids


def plot_all_centroids(filename):
    """
    Plot centroids of all tracks in 3D space, colored by class.
    
    Args:
        filename: Path to the dataset
    """
    centroids = calculate_all_centroids(filename)
    
    # Group by class
    class_centroids = {}
    for c in centroids:
        cls = c['class_name']
        if cls not in class_centroids:
            class_centroids[cls] = []
        class_centroids[cls].append(c)
    
    # Create color map for classes
    classes = list(class_centroids.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))
    class_colors = {cls: colors[i] for i, cls in enumerate(classes)}
    
    # Create figure
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'All Track Centroids ({len(centroids)} tracks, {len(classes)} classes)',
                 fontsize=14, fontweight='bold')
    
    # --- Plot 1: 3D Centroids ---
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    
    for cls in classes:
        tracks = class_centroids[cls]
        xs = [t['centroid_x'] for t in tracks]
        ys = [t['centroid_y'] for t in tracks]
        zs = [t['centroid_z'] for t in tracks]
        ax1.scatter(xs, ys, zs, c=[class_colors[cls]], s=50, 
                    label=f'{cls} ({len(tracks)})', alpha=0.7)
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Centroid Locations')
    ax1.legend(loc='upper left', fontsize=8)
    
    # --- Plot 2: X-Y Centroids (Top-down) ---
    ax2 = fig.add_subplot(2, 2, 2)
    
    for cls in classes:
        tracks = class_centroids[cls]
        xs = [t['centroid_x'] for t in tracks]
        ys = [t['centroid_y'] for t in tracks]
        ax2.scatter(xs, ys, c=[class_colors[cls]], s=50, 
                    label=f'{cls} ({len(tracks)})', alpha=0.7)
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top-Down View (X-Y)')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # --- Plot 3: Centroid statistics by class ---
    ax3 = fig.add_subplot(2, 2, 3)
    
    class_names = []
    mean_distances = []
    
    for cls in classes:
        tracks = class_centroids[cls]
        # Calculate mean distance from origin for each class
        distances = [np.sqrt(t['centroid_x']**2 + t['centroid_y']**2 + t['centroid_z']**2) 
                     for t in tracks]
        class_names.append(cls)
        mean_distances.append(np.mean(distances))
    
    bars = ax3.bar(class_names, mean_distances, color=[class_colors[c] for c in class_names])
    ax3.set_xlabel('Class')
    ax3.set_ylabel('Mean Distance from Origin (m)')
    ax3.set_title('Average Centroid Distance by Class')
    ax3.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, val in zip(bars, mean_distances):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    # --- Plot 4: Track duration (frames) by class ---
    ax4 = fig.add_subplot(2, 2, 4)
    
    mean_frames = []
    for cls in classes:
        tracks = class_centroids[cls]
        frames = [t['num_frames'] for t in tracks]
        mean_frames.append(np.mean(frames))
    
    bars = ax4.bar(class_names, mean_frames, color=[class_colors[c] for c in class_names])
    ax4.set_xlabel('Class')
    ax4.set_ylabel('Mean Number of Frames')
    ax4.set_title('Average Track Duration by Class')
    ax4.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars, mean_frames):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()
    
    return centroids, class_centroids


def plot_frame_by_frame_centroids(filename, object_index=0, window_size=5):
    """
    Calculate and plot rolling centroids over frames for a single track.
    Shows how the centroid evolves over time using a sliding window.
    
    Args:
        filename: Path to the dataset
        object_index: Track index to visualize
        window_size: Number of frames for rolling centroid calculation
    """
    print(f"Loading {filename}...")
    data = np.load(filename, allow_pickle=True)
    track = data[object_index]
    
    x = np.array(track['x'])
    y = np.array(track['y'])
    z = np.array(track['z'])
    timestamps = track['ts']
    class_name = track['class_name']
    
    num_frames = len(x)
    
    # Calculate rolling centroids
    rolling_centroid_x = []
    rolling_centroid_y = []
    rolling_centroid_z = []
    
    for i in range(num_frames):
        start_idx = max(0, i - window_size + 1)
        rolling_centroid_x.append(np.mean(x[start_idx:i+1]))
        rolling_centroid_y.append(np.mean(y[start_idx:i+1]))
        rolling_centroid_z.append(np.mean(z[start_idx:i+1]))
    
    rolling_centroid_x = np.array(rolling_centroid_x)
    rolling_centroid_y = np.array(rolling_centroid_y)
    rolling_centroid_z = np.array(rolling_centroid_z)
    
    # Overall centroid
    overall_centroid = (np.mean(x), np.mean(y), np.mean(z))
    
    print(f"\nTrack {object_index} ({class_name}):")
    print(f"  Frames: {num_frames}")
    print(f"  Overall Centroid: ({overall_centroid[0]:.2f}, {overall_centroid[1]:.2f}, {overall_centroid[2]:.2f}) m")
    print(f"  Rolling window size: {window_size} frames")
    
    # Create figure
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'Frame-by-Frame Centroid Analysis - Track {object_index} ({class_name.upper()})\n'
                 f'Rolling window: {window_size} frames',
                 fontsize=14, fontweight='bold')
    
    time_axis = (timestamps - timestamps[0]) / 1000.0
    time_normalized = np.linspace(0, 1, num_frames)
    
    # --- Plot 1: 3D with rolling centroids ---
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    
    # Original points
    ax1.scatter(x, y, z, c=time_normalized, cmap='Blues', s=30, alpha=0.5, label='Positions')
    
    # Rolling centroids
    ax1.scatter(rolling_centroid_x, rolling_centroid_y, rolling_centroid_z, 
                c=time_normalized, cmap='Reds', s=50, marker='^', alpha=0.8, label='Rolling Centroid')
    
    # Overall centroid
    ax1.scatter([overall_centroid[0]], [overall_centroid[1]], [overall_centroid[2]], 
                c='lime', s=300, marker='*', edgecolors='black', linewidths=2, 
                label='Overall Centroid', zorder=10)
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D View with Rolling Centroids')
    ax1.legend(loc='upper left')
    
    # --- Plot 2: X-Y with rolling centroids ---
    ax2 = fig.add_subplot(2, 2, 2)
    
    ax2.scatter(x, y, c='lightblue', s=30, alpha=0.5, label='Positions', edgecolors='blue')
    ax2.plot(rolling_centroid_x, rolling_centroid_y, 'r-', linewidth=2, alpha=0.7)
    ax2.scatter(rolling_centroid_x, rolling_centroid_y, c=time_normalized, cmap='Reds', 
                s=50, marker='^', label='Rolling Centroid', zorder=5)
    ax2.scatter([overall_centroid[0]], [overall_centroid[1]], c='lime', s=300, marker='*', 
                edgecolors='black', linewidths=2, label='Overall Centroid', zorder=10)
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top-Down View (X-Y)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # --- Plot 3: Rolling centroid position over time ---
    ax3 = fig.add_subplot(2, 2, 3)
    
    ax3.plot(time_axis, rolling_centroid_x, 'r-', linewidth=2, label='Rolling X')
    ax3.plot(time_axis, rolling_centroid_y, 'g-', linewidth=2, label='Rolling Y')
    ax3.plot(time_axis, rolling_centroid_z, 'b-', linewidth=2, label='Rolling Z')
    
    ax3.axhline(y=overall_centroid[0], color='r', linestyle='--', alpha=0.5)
    ax3.axhline(y=overall_centroid[1], color='g', linestyle='--', alpha=0.5)
    ax3.axhline(y=overall_centroid[2], color='b', linestyle='--', alpha=0.5)
    
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Position (m)')
    ax3.set_title('Rolling Centroid Position vs Time')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    # --- Plot 4: Distance from overall centroid over time ---
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Distance of each point from overall centroid
    point_distances = np.sqrt((x - overall_centroid[0])**2 + 
                              (y - overall_centroid[1])**2 + 
                              (z - overall_centroid[2])**2)
    
    # Distance of rolling centroid from overall centroid
    rolling_distances = np.sqrt((rolling_centroid_x - overall_centroid[0])**2 + 
                                (rolling_centroid_y - overall_centroid[1])**2 + 
                                (rolling_centroid_z - overall_centroid[2])**2)
    
    ax4.plot(time_axis, point_distances, 'b-', alpha=0.5, linewidth=1, label='Point Distance')
    ax4.plot(time_axis, rolling_distances, 'r-', linewidth=2, label='Rolling Centroid Distance')
    
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Distance from Overall Centroid (m)')
    ax4.set_title('Distance from Overall Centroid Over Time')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'overall_centroid': overall_centroid,
        'rolling_centroids': (rolling_centroid_x, rolling_centroid_y, rolling_centroid_z),
        'num_frames': num_frames
    }

# 1/21/26: i only want to plot the point clouds rn with the plot_track_point_cloud() function, the rest of the stuff just seems like slop
if __name__ == "__main__":
    filename = "moving_target_dataset.npy"
    
    # Plot single track point cloud with centroid
    print("=" * 60)
    print("SINGLE TRACK POINT CLOUD ANALYSIS")
    print("=" * 60)
    result = plot_track_point_cloud(filename, object_index=0)
    
    # # Plot frame-by-frame rolling centroids
    # print("\n" + "=" * 60)
    # print("FRAME-BY-FRAME CENTROID ANALYSIS")
    # print("=" * 60)
    # rolling_result = plot_frame_by_frame_centroids(filename, object_index=0, window_size=5)
    
    # # Plot all centroids across all tracks
    # print("\n" + "=" * 60)
    # print("ALL TRACKS CENTROID ANALYSIS")
    # print("=" * 60)
    # all_centroids, class_centroids = plot_all_centroids(filename)
    
    # # Print summary table
    # print("\n" + "=" * 60)
    # print("CENTROID SUMMARY (first 10 tracks)")
    # print("=" * 60)
    # print(f"{'Index':<8} {'Class':<15} {'Frames':<8} {'Centroid (x, y, z)':<35}")
    # print("-" * 70)
    # for c in all_centroids[:10]:
    #     print(f"{c['track_index']:<8} {c['class_name']:<15} {c['num_frames']:<8} "
    #           f"({c['centroid_x']:>8.2f}, {c['centroid_y']:>8.2f}, {c['centroid_z']:>8.2f})")
