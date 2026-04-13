#!/usr/bin/env python3

"""

=============================================================================
How to Run
=============================================================================
This script reads 360° camera images (from a ROS1 or ROS2 bag)
and converts them into normal MP4 video(s) such as front, back, or full panorama.

-----------------------------------------------------------------------------
Supported Input Types (from ROS bag):
-----------------------------------------------------------------------------
1. /theta_camera/image              → equirectangular (uncompressed image)
2. /theta_camera/image/compressed   → equirectangular (JPEG/PNG compressed)

-----------------------------------------------------------------------------
Possible Output Types (depending on mode):
-----------------------------------------------------------------------------
- *_pano.mp4        → full 360° panoramic view
- *_front.mp4       → front-facing normal (rectilinear) view
- *_back.mp4        → back-facing normal (rectilinear) view
- *_fish_front.mp4  → front fisheye-style view
- *_fish_back.mp4   → back fisheye-style view
- *_left.mp4 / *_right.mp4 → rectified left/right fisheye videos

-----------------------------------------------------------------------------
Example 1: Convert 360° (equirectangular) images to rectilinear front/back videos
-----------------------------------------------------------------------------
Input :
  - ROS bag file: mydata.bag (or .db3)
  - Topic: /theta_camera/image or /theta_camera/image/compressed
  - Type : equirectangular image
Output:
  - output_front.mp4  (front rectilinear view)
  - output_back.mp4   (back rectilinear view)

Command:

python3 rosbag_omni2rect_mp4.py \
    --bag /home/araya/data/hand_sensor_data_ros2/measurement-ms-20250206_test_48F_1 \
    --topic /theta_camera/theta/image \
    --input-type equirect \
    --equirect-mode views \
    --out-w 960 --out-h 960 \
    --fov 90 \
    --out output_rect.mp4 \
    --ros ros2

-----------------------------------------------------------------------------
Example 2: Convert same input to full 360° panorama video
-----------------------------------------------------------------------------
Input :
  - Same as above (equirectangular image topic)
Output:
  - full_pano.mp4  (complete 360° panorama)

Command:
python3 rosbag_omni2rect_mp4.py \
    --bag /home/araya/data/hand_sensor_data_ros2/measurement-ms-20250206_test_48F_1 \
    --topic /theta_camera/theta/image \
    --input-type equirect \
    --equirect-mode pano \
    --out-w 1920 --out-h 960 \
    --out full_pano.mp4 \
    --ros ros2


-----------------------------------------------------------------------------
Example 3: Convert same input to fisheye-style front/back videos
-----------------------------------------------------------------------------
Input :
  - Same as above (equirectangular image topic)
Output:
  - output_fish_front.mp4  (fisheye front view)
  - output_fish_back.mp4   (fisheye back view)

Command:
         python3 rosbag_omni2rect_mp4.py \
        --bag /home/araya/data/hand_sensor_data_ros2/measurement-ms-20250206_test_48F_1 \
        --topic /theta_camera/theta/image \
        --input-type equirect \
        --equirect-mode fisheye \
        --out-w 960 --out-h 960 \
        --fov 180 \
        --out output_fish.mp4 \
        --ros ros2


-----------------------------------------------------------------------------
Optional Parameters (you can adjust these if needed):
-----------------------------------------------------------------------------
--bag <path>         → Path to ROS1 (.bag) or ROS2 (.db3) file
--topic <name>       → Image topic (e.g., /theta_camera/image/compressed)
--input-type         → "equirect" (360° image) or "fisheye" (dual lens)
--equirect-mode      → "pano", "views", or "fisheye"
--out <path>         → Base name of output MP4 file(s)
--out-w / --out-h    → Output width/height (default 960×960)
--fov                → Field of view in degrees (default 180)
--yaw / --pitch      → Adjust horizontal/vertical view direction
--fps                → Force output frame rate (auto-estimated if 0)
--ros                → Force bag type ("ros1", "ros2", or "auto")

-----------------------------------------------------------------------------
Notes:
- Works automatically for both ROS1 (.bag) and ROS2 (.db3)
- FPS is estimated from timestamps if not specified
- Output videos are saved in the same directory as the input bag
=============================================================================
"""



import argparse
import sys
import os
from pathlib import Path
import numpy as np
import cv2

# --------------------------
# Optional imports (lazy)
# --------------------------
def try_import_ros1():
    try:
        import rosbag
        from cv_bridge import CvBridge
        return rosbag, CvBridge
    except Exception:
        return None, None

def try_import_ros2():
    try:
        from rosbags.highlevel import AnyReader
        # deserialize_cdr is only for very old rosbags; treat as optional
        try:
            from rosbags.serde import deserialize_cdr  # may fail on newer versions
        except Exception:
            deserialize_cdr = None
        return AnyReader, deserialize_cdr
    except Exception as e:
        raise ImportError(f"Failed to import rosbags: {e}") from e

def require_py360():
    try:
        import py360convert
        return py360convert
    except Exception:
        print("ERROR: py360convert not installed. Run: pip install py360convert", file=sys.stderr)
        sys.exit(1)

# --------------------------
# Readers
# --------------------------
def iter_ros1_frames(bag_path, topic, decode_compressed=True):
    """Yield (timestamp_ns, BGR image ndarray) from ROS1 .bag"""
    rosbag, CvBridge = try_import_ros1()
    if rosbag is None:
        raise RuntimeError("ROS1 rosbag or cv_bridge not available. Source a ROS1 env and ensure cv_bridge is installed.")
    bridge = CvBridge()
    bag = rosbag.Bag(str(bag_path))
    try:
        for topic_name, msg, t in bag.read_messages(topics=[topic]):
            stamp_ns = int(t.to_nsec())
            # Handle sensor_msgs/Image
            if msg._type == "sensor_msgs/Image":
                img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                yield stamp_ns, img
            elif msg._type == "sensor_msgs/CompressedImage":
                img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                yield stamp_ns, img
            # Handle sensor_msgs/CompressedImage (alternative check)
            elif msg._type.endswith("sensor_msgs/CompressedImage"):
                if not decode_compressed:
                    continue
                npbuf = np.frombuffer(msg.data, dtype=np.uint8)
                img = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
                if img is not None:
                    yield stamp_ns, img
    finally:
        bag.close()

def iter_ros2_frames(bag_path, topic, decode_compressed=True):
    """Yield (timestamp_ns, BGR image ndarray) from ROS2 rosbag2 (.db3) using rosbags"""
    AnyReader, deserialize_cdr = try_import_ros2()
    if AnyReader is None:
        raise RuntimeError("rosbags not installed. Run: pip install rosbags")
    from pathlib import Path as _Path
    with AnyReader([_Path(str(bag_path))]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise RuntimeError(f"Topic '{topic}' not found in rosbag2.")
        for conn, timestamp, rawdata in reader.messages(connections=conns):
            # Use the reader's deserialize method to avoid deprecation warning
            try:
                msg = reader.deserialize(rawdata, conn.msgtype)
            except AttributeError:
                # Fallback for older rosbags versions
                pass
            if msg is None:
                if deserialize_cdr is None:
                    raise RuntimeError(
                        "Could not deserialize message and no legacy "
                        "deserialize_cdr available. Update rosbags or keep the reader.deserialize path."
                    )
                msg = deserialize_cdr(rawdata, conn.msgtype)


            # sensor_msgs/msg/Image
            if conn.msgtype.endswith("sensor_msgs/msg/Image"):
                enc = getattr(msg, "encoding", "bgr8").lower()
                h, w = int(msg.height), int(msg.width)
                data = np.frombuffer(msg.data, dtype=np.uint8)
                # Map common encodings
                if enc in ("bgr8", "rgb8"):
                    img = data.reshape(h, w, 3)
                    if enc == "rgb8":
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif enc in ("rgba8", "bgra8"):
                    img = data.reshape(h, w, 4)
                    if enc == "rgba8":
                        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                    else:
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                elif enc in ("mono8",):
                    img = data.reshape(h, w)
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:
                    # Fallback: assume 8UC3
                    try:
                        img = data.reshape(h, w, 3)
                    except Exception:
                        continue
                yield int(timestamp), img
            # sensor_msgs/msg/CompressedImage
            elif conn.msgtype.endswith("sensor_msgs/msg/CompressedImage"):
                if not decode_compressed:
                    continue
                npbuf = np.frombuffer(msg.data, dtype=np.uint8)
                img = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
                if img is not None:
                    yield int(timestamp), img

# --------------------------
# Conversions
# --------------------------
def equirect_to_rectilinear(img_bgr, out_w, out_h, fov_deg, yaw_deg, pitch_deg):
    py360convert = require_py360()
    # py360convert expects RGB; convert back to BGR at the end
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rect_rgb = py360convert.e2p(
        img_rgb,
        fov_deg=float(fov_deg),
        u_deg=float(yaw_deg),
        v_deg=float(pitch_deg),
        out_hw=(int(out_h), int(out_w)),
        in_rot_deg=0.0,
    )
    rect_bgr = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2BGR)
    return rect_bgr

def fisheye_to_rectilinear(img_bgr, out_w, out_h, K, D, balance=0.0, fov_scale=1.0):
    """Undistort fisheye using OpenCV fisheye model; requires intrinsics K (3x3) and D (4x1)."""
    h, w = img_bgr.shape[:2]
    K = np.array(K, dtype=np.float64).reshape(3, 3)
    D = np.array(D, dtype=np.float64).reshape(4, 1)
    newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, (w, h), np.eye(3), balance=balance, fov_scale=fov_scale
    )
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), newK, (int(out_w), int(out_h)), cv2.CV_16SC2
    )
    undist = cv2.remap(img_bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return undist

def equirect_to_fisheye(img_bgr, out_w, out_h, fov_deg, yaw_deg, pitch_deg):
    h_eq, w_eq = img_bgr.shape[:2]
    
    # Create output pixel grid
    y, x = np.ogrid[:out_h, :out_w]
    x = x.astype(np.float32) - out_w / 2
    y = y.astype(np.float32) - out_h / 2
    r = np.sqrt(x**2 + y**2)
    max_r = min(out_w, out_h) / 2
    r_norm = r / max_r

    # Mask for valid fisheye circle
    valid_mask = r_norm <= 1.0

    # Map fisheye radius -> polar angle (equisolid)
    fov_rad = np.radians(fov_deg)
    theta = 2.0 * np.arcsin(r_norm * np.sin(fov_rad / 4.0))
    phi = np.arctan2(y, x)            # azimuth

    # Convert polar to 3D ray
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    x3d = sin_t * np.cos(phi)
    y3d = sin_t * np.sin(phi)
    z3d = cos_t

    # Apply yaw (around Y) and pitch (around X)
    yaw_rad = np.radians(yaw_deg)
    pitch_rad = np.radians(pitch_deg)

    # Yaw rotation (Y axis)
    x_rot = x3d * np.cos(yaw_rad) + z3d * np.sin(yaw_rad)
    z_rot = -x3d * np.sin(yaw_rad) + z3d * np.cos(yaw_rad)
    y_rot = y3d

    # Pitch rotation (X axis)
    y_final = y_rot * np.cos(pitch_rad) - z_rot * np.sin(pitch_rad)
    z_final = y_rot * np.sin(pitch_rad) + z_rot * np.cos(pitch_rad)
    x_final = x_rot

    # Convert rotated 3D ray -> spherical coords
    longitude = np.arctan2(x_final, z_final)
    latitude  = np.arcsin(np.clip(y_final, -1.0, 1.0))

    # Map to equirectangular coordinates
    u = (longitude / np.pi + 1.0) * (w_eq / 2.0)
    v = (latitude / (np.pi/2) + 1.0) * (h_eq / 2.0)

    u = np.clip(u, 0, w_eq - 1).astype(np.float32)
    v = np.clip(v, 0, h_eq - 1).astype(np.float32)

    # Remap
    fisheye_img = cv2.remap(img_bgr, u, v,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))

    # Circular mask
    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.circle(mask, (out_w // 2, out_h // 2), int(max_r), 255, -1)
    fisheye_img = cv2.bitwise_and(fisheye_img, fisheye_img, mask=mask)

    return fisheye_img

# --------------------------
# FPS helpers
# --------------------------
def estimate_fps_from_timestamps_ns(ts_ns_list):
    if len(ts_ns_list) < 2:
        return 30.0
    dts = np.diff(np.array(ts_ns_list, dtype=np.int64)) / 1e9
    # Use median to be robust to spikes
    med_dt = float(np.median(dts))
    if med_dt <= 0:
        return 30.0
    return max(1.0, min(120.0, 1.0 / med_dt))

# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser(description="Convert 360° omni frames in rosbag to rectilinear MP4.")
    ap.add_argument("--bag", required=True, default="output.bag",
                    help="Path to ROS bag (.bag for ROS1, directory or .db3 for ROS2).")
    ap.add_argument("--topic", default="/theta_camera/theta/image",
                    help="Image topic (e.g., /camera/omni/image_raw or /image/compressed)")
    ap.add_argument("--out", default="output.mp4", help="Output MP4 path")
    ap.add_argument("--input-type", choices=["equirect", "fisheye"], default="fisheye",
                    help="Type of omni image")
    ap.add_argument("--out-w", type=int, default=960, help="Output width")
    ap.add_argument("--out-h", type=int, default=960, help="Output height")
    ap.add_argument("--fov", type=float, default=180.0, help="(equirect) Field of view in degrees")
    ap.add_argument("--yaw", type=float, default=0.0, help="(equirect) Yaw in degrees (left/right)")
    ap.add_argument("--pitch", type=float, default=0.0, help="(equirect) Pitch in degrees (up/down)")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="Frames per second for output video. <=0 = auto (estimate from timestamps).")
    
    ap.add_argument("--equirect-mode", choices=["pano", "views", "fisheye"], default="views",
                help="For equirect input: 'pano' keeps full panorama, 'views' extracts rectilinear views, 'fisheye' extracts fisheye front/back.")

    # Left fisheye defaults
    ap.add_argument("--fx-left", type=float, default=293.03802433)
    ap.add_argument("--fy-left", type=float, default=295.08132353)
    ap.add_argument("--cx-left", type=float, default=482.0480437)
    ap.add_argument("--cy-left", type=float, default=477.73506037)
    ap.add_argument("--k1-left", type=float, default=0.07743405)
    ap.add_argument("--k2-left", type=float, default=-0.0964413)
    ap.add_argument("--k3-left", type=float, default=0.05114843)
    ap.add_argument("--k4-left", type=float, default=-0.00915618)

    # Right fisheye defaults
    ap.add_argument("--fx-right", type=float, default=296.02325654)
    ap.add_argument("--fy-right", type=float, default=297.6657949)
    ap.add_argument("--cx-right", type=float, default=477.30027417)
    ap.add_argument("--cy-right", type=float, default=478.47155026)
    ap.add_argument("--k1-right", type=float, default=0.04498398)
    ap.add_argument("--k2-right", type=float, default=-0.04063531)
    ap.add_argument("--k3-right", type=float, default=0.01360406)
    ap.add_argument("--k4-right", type=float, default=-0.00049651)

    ap.add_argument("--ros", choices=["auto", "ros1", "ros2"], default="auto",
                    help="Force ROS bag reader. 'auto' tries to infer/available libs")
    args = ap.parse_args()

    bag_path = Path(args.bag)
    if not bag_path.exists():
        print(f"Bag not found: {bag_path}", file=sys.stderr)
        sys.exit(1)

    # Pick reader - Fixed logic
    reader = None
    ext = bag_path.suffix.lower()
    
    if args.ros == "ros1" or (args.ros == "auto" and ext == ".bag"):
        try:
            # Test if we can read at least one frame
            test_reader = iter_ros1_frames(bag_path, args.topic)
            next(test_reader)  # Try to get first frame
            reader = lambda: iter_ros1_frames(bag_path, args.topic)
            print("[info] Using ROS1 bag reader")
        except StopIteration:
            print(f"No frames found on topic '{args.topic}' in ROS1 bag.", file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            if args.ros == "ros1":
                print(f"Failed to open as ROS1 bag: {e}", file=sys.stderr)
                sys.exit(3)
            reader = None

    if reader is None:
        # Try ROS2
        try:
            test_reader = iter_ros2_frames(bag_path, args.topic)
            next(test_reader)  # Try to get first frame
            reader = lambda: iter_ros2_frames(bag_path, args.topic)
            print("[info] Using ROS2 bag reader")
        except StopIteration:
            print(f"No frames found on topic '{args.topic}' in ROS2 bag.", file=sys.stderr)
            sys.exit(2)
        except Exception as e:
            print(f"Failed to open as ROS2 bag: {e}", file=sys.stderr)
            sys.exit(3)

    # Auto-FPS (one quick pass over timestamps)
    fps = args.fps
    if fps <= 0:
        ts = []
        for tns, _ in reader():
            ts.append(tns)
            if len(ts) >= 2000:  # cap for speed
                break
        if len(ts) < 2:
            fps = 30.0
        else:
            fps = estimate_fps_from_timestamps_ns(ts)
        print(f"[info] Estimated FPS: {fps:.2f}")

    out_w, out_h = int(args.out_w), int(args.out_h)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = Path(args.out)

    # Initialize video writers based on mode
    if args.input_type == "equirect":
        if args.equirect_mode == "pano":
            vw_pano = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_pano.mp4")),
                                    fourcc, fps, (out_w, out_h))
            if not vw_pano.isOpened():
                print("ERROR: Could not open pano VideoWriter.", file=sys.stderr)
                sys.exit(4)
        elif args.equirect_mode == "views":
            vw_front = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_front.mp4")),
                                    fourcc, fps, (out_w, out_h))
            vw_back = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_back.mp4")),
                                    fourcc, fps, (out_w, out_h))
            if not vw_front.isOpened() or not vw_back.isOpened():
                print("ERROR: Could not open front/back VideoWriters.", file=sys.stderr)
                sys.exit(4)
        elif args.equirect_mode == "fisheye":
            vw_front = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_fish_front.mp4")),
                                    fourcc, fps, (out_w, out_h))
            vw_back = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_fish_back.mp4")),
                                    fourcc, fps, (out_w, out_h))
            if not vw_front.isOpened() or not vw_back.isOpened():
                print("ERROR: Could not open fisheye front/back VideoWriters.", file=sys.stderr)
                sys.exit(4)
    else:  # fisheye
        vw_left = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_left.mp4")),
                                  fourcc, fps, (out_w, out_h))
        vw_right = cv2.VideoWriter(str(out_path.with_name(out_path.stem + "_right.mp4")),
                                   fourcc, fps, (out_w, out_h))
        if not vw_left.isOpened() or not vw_right.isOpened():
            print("ERROR: Could not open VideoWriters. Check output path and codec support.", file=sys.stderr)
            sys.exit(4)

    # Prepare fisheye intrinsics if needed
    if args.input_type == "fisheye":
        K_left = [[args.fx_left, 0.0, args.cx_left],
                [0.0, args.fy_left, args.cy_left],
                [0.0, 0.0, 1.0]]
        D_left = [args.k1_left, args.k2_left, args.k3_left, args.k4_left]

        K_right = [[args.fx_right, 0.0, args.cx_right],
                [0.0, args.fy_right, args.cy_right],
                [0.0, 0.0, 1.0]]
        D_right = [args.k1_right, args.k2_right, args.k3_right, args.k4_right]

    frame_count = 0
    try:
        for tns, img in reader():
            if img is None:
                continue

            # Convert based on input type
            if args.input_type == "equirect":
                if args.equirect_mode == "pano":
                    # Resize to output dimensions if needed
                    if img.shape[:2] != (out_h, out_w):
                        img_resized = cv2.resize(img, (out_w, out_h))
                    else:
                        img_resized = img
                    vw_pano.write(img_resized)
                    
                elif args.equirect_mode == "views":
                    rect_front = equirect_to_rectilinear(img, out_w, out_h,
                                                        fov_deg=args.fov, yaw_deg=0, pitch_deg=0)
                    rect_back  = equirect_to_rectilinear(img, out_w, out_h,
                                                        fov_deg=args.fov, yaw_deg=180, pitch_deg=0)
                    vw_front.write(rect_front)
                    vw_back.write(rect_back)

                elif args.equirect_mode == "fisheye":                  
                    fish_front = equirect_to_fisheye(img, out_w, out_h,
                                                    fov_deg=args.fov, yaw_deg=0, pitch_deg=0)
                    fish_back  = equirect_to_fisheye(img, out_w, out_h,
                                                    fov_deg=args.fov, yaw_deg=180, pitch_deg=0)



                    vw_front.write(fish_front)
                    vw_back.write(fish_back)

            else:  # fisheye input
                # split the 1920x960 into two 960x960 fisheyes
                h, w = img.shape[:2]
                if w != 1920 or h != 960:
                    print(f"[warn] unexpected frame size {w}x{h}, expected 1920x960", flush=True)
                    continue

                left_img = img[:, :960, :]
                right_img = img[:, 960:, :]

                left_rect = fisheye_to_rectilinear(left_img, out_w, out_h, K_left, D_left)
                right_rect = fisheye_to_rectilinear(right_img, out_w, out_h, K_right, D_right)

                vw_left.write(left_rect)
                vw_right.write(right_rect)

            frame_count += 1
            if frame_count % 200 == 0:
                print(f"[info] Wrote {frame_count} frames...", flush=True)
                
    finally:
        # Clean up video writers
        if args.input_type == "equirect":
            if args.equirect_mode == "pano":
                vw_pano.release()
            elif args.equirect_mode in ("views", "fisheye"):
                vw_front.release()
                vw_back.release()
        else:  # fisheye
            vw_left.release()
            vw_right.release()

    if frame_count == 0:
        print("No frames written. Check topic name and input type.", file=sys.stderr)
        sys.exit(6)

    # Final status message
    if args.input_type == "equirect":
        if args.equirect_mode == "pano":
            print(f"[done] Wrote {frame_count} frames to {out_path.stem}_pano.mp4 at {fps:.2f} FPS.")
        elif args.equirect_mode == "views":
            print(f"[done] Wrote {frame_count} frames to "
                f"{out_path.stem}_front.mp4 and {out_path.stem}_back.mp4 at {fps:.2f} FPS.")
        elif args.equirect_mode == "fisheye":
            print(f"[done] Wrote {frame_count} frames to "
                f"{out_path.stem}_fish_front.mp4 and {out_path.stem}_fish_back.mp4 at {fps:.2f} FPS.")
    else:  # fisheye
        print(f"[done] Wrote {frame_count} frames to "
              f"{out_path.stem}_left.mp4 and {out_path.stem}_right.mp4 at {fps:.2f} FPS.")

if __name__ == "__main__":
    main()