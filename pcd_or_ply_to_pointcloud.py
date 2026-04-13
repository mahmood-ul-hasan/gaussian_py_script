#!/usr/bin/env python3

"""
ROS2 Point Cloud Publisher (PCD/PLY → PointCloud2)

============================================================
📌 OVERVIEW
============================================================
This script loads a 3D point cloud file (.pcd or .ply) using Open3D
and publishes it as a ROS2 PointCloud2 message.

It is useful for:
- Visualizing static point clouds in RViz2
- Testing SLAM / mapping pipelines
- Replaying pre-recorded 3D data in ROS2
- Debugging perception systems

============================================================
⚙️ REQUIREMENTS
============================================================
Make sure the following are installed:

    ROS2 (Humble or compatible)
    pip install open3d

============================================================
📂 CONFIGURATION
============================================================
Update the file path inside the script:

    file_path = "/path/to/your/file.pcd"  or  ".ply"

You can use:
- .pcd (Point Cloud Data)
- .ply (Polygon File Format)

============================================================
🚀 USAGE
============================================================

1. Source ROS2:

    source /opt/ros/humble/setup.bash

2. Run the script:

    python3 pcd_or_ply_to_pointcloud.py

3. Visualize in RViz2:

    rviz2

   Add:
    → PointCloud2 topic: /pcd_points
    → Fixed Frame: map

============================================================
🔍 FEATURES
============================================================
✔ Supports .pcd and .ply files  
✔ Uses Open3D for robust loading  
✔ Applies voxel downsampling (optional optimization)  
✔ Publishes periodically to ROS2 topic  
✔ Compatible with RViz2 visualization  

============================================================
⚠️ NOTES
============================================================
- Large point clouds are downsampled for performance.
- Publishing interval is set to 90 seconds (adjust if needed).
- Frame ID is set to "map" (change if required).
- Ensure correct ROS2 environment is sourced before running.

============================================================
🛠 TROUBLESHOOTING
============================================================
1. File not found
   → Check file path

2. No points loaded
   → Verify file integrity

3. RViz shows nothing
   → Check:
        - Topic name (/pcd_points)
        - Fixed frame ("map")
        - QoS settings

============================================================
"""

import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import open3d as o3d


class PointCloudPublisher(Node):
    def __init__(self):
        super().__init__('pointcloud_publisher')
        self.publisher_ = self.create_publisher(PointCloud2, 'pcd_points', 10)

        # === Configurable path ===
        file_path = '/root/data/new_jig_data/2025-11-10-08-41-10_office_road_full.ply'  # <-- You can use .pcd or .ply here

        # === Load point cloud ===
        if not os.path.exists(file_path):
            self.get_logger().error(f"File not found: {file_path}")
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ['.pcd', '.ply']:
            self.get_logger().error("Unsupported file type! Please provide a .pcd or .ply file.")
            return

        self.get_logger().info(f'Loading {ext} file: {file_path}')
        pcd = o3d.io.read_point_cloud(file_path)

        if not pcd.has_points():
            self.get_logger().error("Failed to load any points from the file.")
            return

        self.get_logger().info(f"Original point count: {len(pcd.points)}")

        # === Optional: Apply voxel downsampling ===
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        self.get_logger().info(f"Filtered point count: {len(pcd.points)}")

        # Convert to list for publishing
        self.points = list(pcd.points)

        # Publish periodically
        self.timer = self.create_timer(90.0, self.timer_callback)

    def timer_callback(self):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = 'map'

        msg = pc2.create_cloud_xyz32(header, self.points)
        self.publisher_.publish(msg)
        self.get_logger().info(f'Published PointCloud2 message with {len(self.points)} points.')


def main():
    rclpy.init()
    node = PointCloudPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down...')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
