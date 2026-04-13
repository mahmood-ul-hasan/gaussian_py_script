#!/usr/bin/env python3
"""
ROS2 Bag Image Extraction Script (Equirectangular / Standard Images)

============================================================
📌 OVERVIEW
============================================================
This script extracts images from a ROS2 bag file using the
`rosbags` Python library — without requiring a full ROS2 installation.

It is especially useful for:
- Extracting equirectangular images (e.g., Ricoh Theta cameras)
- Preparing datasets for computer vision / 3D reconstruction
- Converting ROS2 bag image streams into standard image files (JPG/PNG)

The script automatically:
- Detects image topics (if not provided)
- Handles both compressed and raw image messages
- Converts various encodings (RGB, BGR, Mono, RGBA, etc.)
- Saves images with timestamps as filenames
- Generates a timestamps.txt file for synchronization

============================================================
⚙️ REQUIREMENTS
============================================================
Install required Python packages:

    pip install rosbags opencv-python numpy

No ROS2 installation is required.

============================================================
📂 INPUT
============================================================
- ROS2 bag directory (not a .db3 file directly, but the folder containing it)

Example:
    /path/to/rosbag/

============================================================
📤 OUTPUT
============================================================
- Extracted images saved in the output folder
- Filenames are based on timestamps:
      1678451234.123456.jpg
- A timestamps file:
      timestamps.txt

Format of timestamps.txt:
      # timestamp filename
      1678451234.123456 1678451234.123456.jpg

============================================================
🚀 USAGE
============================================================

Basic usage (auto-detect image topic):

    python3 extract_images_from_bag.py <bag_path> <output_folder>

Example:

    python3 extract_360_images_from_bag.py ./rosbag ./output_images

------------------------------------------------------------

Specify topic manually:

    python3 extract_images_from_bag.py <bag_path> <output_folder> \
        --topic /camera/image

------------------------------------------------------------

Choose image format:

    --format jpg   (default)
    --format png

Example:

    python3 extract_images_from_bag.py ./rosbag ./output \
        --format png

------------------------------------------------------------

Set JPEG quality (only for JPG):

    --quality 95   (default)

Example:

    python3 extract_images_from_bag.py ./rosbag ./output \
        --format jpg --quality 90

============================================================
🔍 FEATURES
============================================================
✔ Auto-detects image topics (Ricoh, Theta, generic image topics)  
✔ Supports:
    - sensor_msgs/Image
    - sensor_msgs/CompressedImage  
✔ Handles encodings:
    - bgr8, rgb8
    - mono8, 8UC1
    - bgra8, rgba8  
✔ Converts all outputs to standard OpenCV BGR format  
✔ Saves timestamps for synchronization (useful for SLAM / NeRF / GS)  
✔ Works completely outside ROS2 environment  

============================================================
⚠️ NOTES
============================================================
- If auto-detection fails, you must specify the topic manually.
- Large bags may take time depending on size and disk speed.
- Ensure enough storage space for extracted images.
- For high-frequency topics, output folder may grow quickly.

============================================================
🛠 TROUBLESHOOTING
============================================================
1. ERROR: rosbags not installed
   → Run:
        pip install rosbags

2. Topic not found
   → Run script once and check printed topics, then pass --topic

3. Unsupported encoding
   → Extend encoding handling inside the script if needed

============================================================
📎 USE CASES
============================================================
- Gaussian Splatting dataset preparation
- NeRF pipelines
- SLAM / Visual Odometry datasets
- Robotics camera data extraction
- 360° image dataset generation

============================================================
👨‍💻 AUTHOR / PURPOSE
============================================================
Designed for flexible, ROS-independent dataset extraction
for robotics and computer vision workflows.

============================================================
"""


import os
import sys
import cv2
import numpy as np
from pathlib import Path
import argparse

try:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import get_types_from_msg, register_types
except ImportError:
    print("ERROR: rosbags not installed.")
    print("Install with: pip install rosbags")
    sys.exit(1)


def extract_images(bag_path, output_folder, topic_name=None, format='jpg', quality=95):
    """
    Extract images from a ROS2 rosbag using rosbags library.
    
    Args:
        bag_path: Path to the rosbag directory
        output_folder: Where to save extracted images
        topic_name: Specific topic to extract (auto-detect if None)
        format: Image format ('jpg' or 'png')
        quality: JPEG quality (0-100, only for jpg)
    """
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    bag_path = Path(bag_path)
    
    print(f"Opening bag: {bag_path}")
    print(f"Output folder: {output_folder}")
    
    with AnyReader([bag_path]) as reader:
        # List available topics
        connections = list(reader.connections)
        
        print(f"\nFound {len(connections)} topics in bag:")
        for conn in connections:
            print(f"  - {conn.topic} ({conn.msgtype})")
        
        # Auto-detect image topic if not specified
        if not topic_name:
            for conn in connections:
                topic = conn.topic.lower()
                if "ricoh" in topic or "theta" in topic or "equirect" in topic or "image" in topic:
                    if "image" in conn.msgtype.lower():
                        topic_name = conn.topic
                        print(f"\nAuto-detected image topic: {topic_name}")
                        break
        
        if not topic_name:
            print("\nERROR: Could not auto-detect image topic.")
            print("Please specify topic with --topic argument")
            print("\nExample:")
            print("  python3 extract_images_from_bag.py /path/to/bag /path/to/output \\")
            print("      --topic /ricoh_theta_z1_camera/image")
            sys.exit(1)
        
        # Find the connection for this topic
        target_conn = None
        for conn in connections:
            if conn.topic == topic_name:
                target_conn = conn
                break
        
        if not target_conn:
            print(f"\nERROR: Topic '{topic_name}' not found in bag.")
            print("Available image topics:")
            for conn in connections:
                if "image" in conn.msgtype.lower():
                    print(f"  - {conn.topic}")
            sys.exit(1)
        
        print(f"\nExtracting from topic: {topic_name}")
        print(f"Message type: {target_conn.msgtype}")
        print(f"Format: {format}")
        if format.lower() in ['jpg', 'jpeg']:
            print(f"JPEG quality: {quality}")
        
        # Open timestamp file
        timestamp_file = output_path / "timestamps.txt"
        
        count = 0
        
        with open(timestamp_file, 'w') as ts_file:
            ts_file.write("# timestamp filename\n")
            
            # Iterate through messages
            for connection, timestamp, rawdata in reader.messages(connections=[target_conn]):
                # Deserialize message
                msg = reader.deserialize(rawdata, connection.msgtype)
                
                # Convert timestamp (nanoseconds to seconds)
                timestamp_sec = timestamp / 1e9
                
                # Handle different image message types
                img = None
                
                if "CompressedImage" in connection.msgtype:
                    # Compressed image
                    try:
                        np_arr = np.frombuffer(msg.data, np.uint8)
                        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    except Exception as e:
                        print(f"Warning: Failed to decode compressed image: {e}")
                        continue
                        
                elif "Image" in connection.msgtype:
                    # Uncompressed image
                    try:
                        encoding = msg.encoding.lower()
                        height = msg.height
                        width = msg.width
                        data = bytes(msg.data)
                        
                        # Convert based on encoding
                        if encoding in ["bgr8"]:
                            img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                        elif encoding in ["rgb8"]:
                            img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        elif encoding in ["mono8", "8UC1"]:
                            img = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
                            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                        elif encoding in ["bgra8"]:
                            img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
                            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                        elif encoding in ["rgba8"]:
                            img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
                            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                        else:
                            print(f"Warning: Unsupported encoding: {encoding}")
                            continue
                            
                    except Exception as e:
                        print(f"Warning: Failed to decode image: {e}")
                        continue
                
                if img is None:
                    continue
                
                # Save image
                filename = f"{timestamp_sec:.6f}.{format}"
                filepath = output_path / filename
                
                if format.lower() in ['jpg', 'jpeg']:
                    cv2.imwrite(str(filepath), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                else:
                    cv2.imwrite(str(filepath), img)
                
                # Write to timestamp file
                ts_file.write(f"{timestamp_sec:.6f} {filename}\n")
                
                count += 1
                if count % 10 == 0:
                    print(f"Extracted {count} images...", end='\r')
        
        print(f"\n✓ Extracted {count} images to {output_folder}")
        print(f"✓ Timestamps saved to {timestamp_file}")
        
        # Print sample
        if count > 0:
            print(f"\nSample filenames:")
            files = sorted(output_path.glob(f"*.{format}"))[:3]
            for f in files:
                print(f"  {f.name}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract equirectangular images from ROS2 bag using rosbags library'
    )
    parser.add_argument('bag_path', help='Path to rosbag directory')
    parser.add_argument('output_folder', help='Output folder for images')
    parser.add_argument('--topic', default=None, help='Image topic (auto-detect if not specified)')
    parser.add_argument('--format', default='jpg', choices=['jpg', 'jpeg', 'png'], 
                       help='Image format (default: jpg)')
    parser.add_argument('--quality', type=int, default=95, 
                       help='JPEG quality 0-100 (default: 95)')
    
    args = parser.parse_args()
    
    extract_images(
        args.bag_path,
        args.output_folder,
        topic_name=args.topic,
        format=args.format,
        quality=args.quality
    )


if __name__ == "__main__":
    main()