
# Gaussian Splatting Data Preparation Toolkit

This repository contains a collection of Python scripts for **data extraction, preparation, and visualization from ROS bags**, specifically designed for **Gaussian Splatting and 3D reconstruction workflows**.

It helps transform raw robotics data into structured datasets and visual outputs suitable for:
- Gaussian Splatting
- NeRF
- SLAM / Visual Odometry

---

## 📦 Scripts

---

## 1. rosbag_omni2rect_mp4.py

📄 Reference: :contentReference[oaicite:0]{index=0}

This script converts **360° camera data from ROS bags into standard MP4 videos**.

### Purpose
Used for converting **equirectangular or fisheye images** into usable formats for:
- Training datasets
- Visualization
- Perspective view generation

### Supported Outputs
- Full 360° panorama (`*_pano.mp4`)
- Front / Back views (`*_front.mp4`, `*_back.mp4`)
- Fisheye projections (`*_fish_front.mp4`, `*_fish_back.mp4`)
- Left / Right views (dual fisheye cameras)

### Key Features
- Supports ROS1 (`.bag`) and ROS2 (`.db3`)
- Automatic FPS estimation from timestamps
- Multiple output modes from single input
- Flexible control over FOV, yaw, pitch

### Usage
```bash
python3 rosbag_omni2rect_mp4.py \
    --bag <bag_path> \
    --topic <topic> \
    --input-type equirect \
    --equirect-mode views \
    --out output.mp4
````

---

## 2. extract_360_images_from_bag.py

📄 Reference: 

This script extracts images from ROS2 bags and saves them as image files.

### Purpose

Used for creating **image datasets required for Gaussian Splatting and NeRF pipelines**.

### Output Structure

```
output_folder/
 ├── 1234567890.123.jpg
 ├── 1234567890.456.jpg
 └── timestamps.txt
```

### Key Features

* Auto-detects image topics
* Supports compressed and raw images
* Handles multiple encodings (RGB, BGR, Mono, RGBA)
* Saves timestamps for synchronization

### Usage

```bash
python3 extract_images_from_bag.py <bag_path> <output_folder>
```

Optional:

```bash
--topic /camera/image
--format png
--quality 90
```

---

## 3. rosbag_images_viewer.py

📄 Reference: 

This script displays image frames from a ROS bag in real-time.

### Purpose

Used for **quick inspection and validation of data before extraction**.

### Key Features

* Supports:

  * `sensor_msgs/Image`
  * `sensor_msgs/CompressedImage`
* No ROS installation required
* Automatically resizes images for display
* Lists available topics if incorrect one is provided

### Usage

Update inside script:

```python
BAG_PATH = "/path/to/bag"
IMAGE_TOPIC = "/camera/image/compressed"
```

Run:

```bash
python3 rosbag_images_viewer.py
```

Control:

* `ESC` → Exit

---

## 4. pcd_or_ply_to_pointcloud.py

This script loads a `.pcd` or `.ply` file and publishes it as a **ROS2 PointCloud2 message**.

### Purpose

Used for **visualizing 3D point cloud data in RViz2**, especially:

* Gaussian Splatting outputs
* SLAM maps
* Reconstruction results

### Key Features

* Supports `.pcd` and `.ply`
* Uses Open3D for processing
* Applies voxel downsampling
* Publishes to `/pcd_points`

### Usage

```bash
source /opt/ros/humble/setup.bash
python3 pcd_or_ply_to_pointcloud.py
```

Then open:

```bash
rviz2
```

Set:

* Topic → `/pcd_points`
* Fixed Frame → `map`

---

## 5. pointcloud_to_mesh.py

📄 Reference: 

This script converts a point cloud into a **3D mesh** using Open3D.

### Purpose

Used for generating **surface meshes from point clouds**, useful for:

* Visualization
* Surface reconstruction
* Post-processing Gaussian Splatting outputs

### Methods Implemented

#### 1. Ball Pivoting Algorithm (BPA)

* Works well for structured point clouds
* Preserves geometry details

#### 2. Poisson Reconstruction

* Produces smooth surfaces
* Good for dense reconstructions

### Key Features

* Noise removal using statistical filtering
* Normal estimation and orientation
* Mesh cleaning (removing bad triangles)
* Color mapping based on height
* Saves output meshes:

  * `_poisson.ply`
  * `_bpa.ply`

### Usage

```bash
python3 pointcloud_to_mesh.py
```

---

## ⚙️ Requirements

Install all dependencies:

```bash
pip install rosbags opencv-python numpy open3d py360convert matplotlib
```

### ROS2 (required only for point cloud publisher)

```bash
source /opt/ros/humble/setup.bash
```

---

## 🔍 Features

* Works with both **ROS1 and ROS2**
* No ROS required for most scripts
* Supports multiple image formats and encodings
* Handles 360° camera data (equirectangular & fisheye)
* End-to-end pipeline for 3D reconstruction workflows

---

## ⚠️ Notes

* Ensure correct topic names are used
* Large datasets require sufficient storage
* Processing may take time for high-resolution data
* RViz visualization requires proper frame configuration

---

## 📎 Use Cases

* Gaussian Splatting dataset preparation
* NeRF training pipelines
* 360° camera processing (e.g., Ricoh Theta)
* Robotics mapping and SLAM
* 3D reconstruction and mesh generation

---

## 👨‍💻 Author

Designed for efficient **ROS data processing and 3D reconstruction workflows**.
