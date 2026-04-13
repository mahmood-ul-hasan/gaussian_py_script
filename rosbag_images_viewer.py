#!/usr/bin/env python3

"""
ROS Bag Image Viewer (Real-Time Playback)

============================================================
📌 OVERVIEW
============================================================
This script reads a ROS bag file and displays image frames
in real-time using OpenCV.

It supports both:
- sensor_msgs/CompressedImage
- sensor_msgs/Image (raw images)

The script is useful for:
- Quickly previewing camera data inside a rosbag
- Verifying recorded image topics
- Debugging dataset quality before extraction
- Visual inspection of robotics / SLAM / CV data

No full ROS environment is required — it uses the `rosbags`
Python library to read bag files directly.

============================================================
⚙️ REQUIREMENTS
============================================================
Install dependencies:

    pip install rosbags opencv-python numpy

============================================================
📂 CONFIGURATION
============================================================
Update these variables before running:

    BAG_PATH     → Path to your .bag file
    IMAGE_TOPIC  → Image topic to visualize

Example:

    BAG_PATH = Path("/path/to/your/file.bag")
    IMAGE_TOPIC = "/camera/image/compressed"

============================================================
🚀 USAGE
============================================================

Run the script:

    python3 rosbag_images_viewer.py

Controls:
    ESC → Exit viewer

============================================================
🖥 DISPLAY SETTINGS
============================================================
The viewer automatically resizes images to fit your screen.

You can adjust:

    MAX_WIDTH  → Maximum window width
    MAX_HEIGHT → Maximum window height

============================================================
🔍 FEATURES
============================================================
✔ Real-time playback of image stream  
✔ Supports compressed and raw image messages  
✔ Automatic resizing to fit screen  
✔ Simple ESC-based exit  
✔ Prints available topics if selected one is not found  

============================================================
⚠️ NOTES
============================================================
- Ensure the correct topic name is provided.
- If topic is incorrect, script will list all available topics.
- Large images are resized for display (original data unchanged).
- Playback speed depends on system performance (not exact real-time).

============================================================
🛠 TROUBLESHOOTING
============================================================
1. Topic not found
   → Check printed topic list and update IMAGE_TOPIC

2. Module not found (rosbags / cv2)
   → Install dependencies:
        pip install rosbags opencv-python numpy

3. Window not appearing
   → Make sure GUI is supported (not headless environment)

============================================================
📎 USE CASES
============================================================
- Dataset inspection before extraction
- ROS bag validation
- Camera debugging
- Preprocessing for Gaussian Splatting / NeRF pipelines

============================================================
"""

import cv2
import numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

BAG_PATH = Path("/media/araya/rdx/new_jig_office_road_data_ros1/2025-11-10-10-58-56_office_full_map_day2.bag")
IMAGE_TOPIC = "/usb/image/compressed"






# Max window size (adjust for your screen)
MAX_WIDTH = 1280
MAX_HEIGHT = 800
# ===============================================


def resize_to_screen(img, max_w, max_h):
    """Resize image to fit inside max_w x max_h, keeping aspect ratio"""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h))


def main():
    # Correct typestore for ROS2 bags
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    # Create resizable window
    cv2.namedWindow("rosbag image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("rosbag image", MAX_WIDTH, MAX_HEIGHT)

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        conns = [c for c in reader.connections if c.topic == IMAGE_TOPIC]

        if not conns:
            print("❌ Topic not found in bag")
            print("Available topics:")
            for c in reader.connections:
                print(" ", c.topic, "->", c.msgtype)
            return

        print("✅ Viewing images (ESC to quit)")

        for conn, timestamp, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)

            # -------- Compressed Image --------
            if conn.msgtype.endswith("sensor_msgs/msg/CompressedImage"):
                img = cv2.imdecode(
                    np.frombuffer(msg.data, np.uint8),
                    cv2.IMREAD_COLOR
                )

            # -------- Raw Image (fallback) --------
            elif conn.msgtype.endswith("sensor_msgs/msg/Image"):
                img = np.frombuffer(msg.data, dtype=np.uint8)
                img = img.reshape(msg.height, msg.width, -1)

            else:
                continue

            # Resize to fit screen
            img = resize_to_screen(img, MAX_WIDTH, MAX_HEIGHT)

            cv2.imshow("rosbag image", img)

            if cv2.waitKey(1) == 27:  # ESC
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
