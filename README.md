# Scripts to visualize data from Open Radar Initiative 

[Github for Open Radar Initiative's Dataset](https://github.com/openradarinitiative/open_radar_datasets)

If you want to visualize the data with the following scripts, you'll need to download the [dataset](https://drive.google.com/file/d/1CJyTqtCM4kOSQt2X7n2NgWCVEqou8RCB/view)

The dataset is broken up into 350 "tracks", which represent recordings of an object being tracked over a period of time.
- Each track has 44 frames, which we can extract range, velocity, azimuth, and other information from (full data layout is specified in the Open Radar Initiative Github)
- There are 4 classes of objects: vehicle, pedestrian, bicycle, UAV

---
`range_doppler_map.py`: plots a range-Doppler map and a range vs. velocity line graph over 44 frames in 1 track <br>
`point_cloud_visualization.py`: uses the x,y,z arrays from 1 track to plot each frame as a point cloud, and then uses the mean of the arrays to calculate a centroid <br>
`doppler_vs_time.py`: plots the full Doppler spectrum over time (note that this differs from the 'velocity' array) <br>
- the Doppler spectrum is a 2D array of shape (44, 1008) whereas the velocity array is a 1D array of shape (44)

---
Make sure to start a virtual environment and install the following dependencies within your venv:
1. `python -m venv .venv`<br>
2. `source .venv/bin/activate` (if on macOS/Linux) or `.venv\Scripts\activate.bat` (if on Windows)<br>
3. `pip -m install matplotlib numpy`<br>