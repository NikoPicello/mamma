#!/usr/bin/env python3
"""
Merge independent per-camera OpenCV calibration files into a single YAML file.

Each input file (one per camera, named after the camera, e.g. "HA2") is an
OpenCV FileStorage document holding:

    K : 3x3 intrinsic matrix          [fx, 0, cx; 0, fy, cy; 0, 0, 1]
    D : 1xN distortion coefficients   (radtan / plumb-bob: k1, k2, p1, p2, k3, ...)
    R : 3x3 rotation     \\   WORLD -> CAMERA transform
    T : 3x1 translation  /   ( X_cam = R * X_world + T )

The merged file uses the OPPOSITE convention: it stores the CAMERA -> WORLD
transform (the pose of each camera expressed in the reference frame), as a
translation vector and a [w, x, y, z] rotation quaternion.

The reference ("world") frame is the camera given by --reference (default: HA2).
Every camera pose is expressed relative to that camera, so the reference camera
itself comes out as the identity pose ([0,0,0] / [1,0,0,0]).

Output format (matches configs/examples/calib/*.yaml):

    cameras:
      HA2:
        camera_model: pinhole
        distortion_model: radtan
        intrinsics: [fx, fy, cx, cy]
        distortion_coeffs: [k1, k2, p1, p2]
        resolution: [width, height]
        translation: [x, y, z]
        rotation_quaternion: [w, x, y, z]

Besides the CLI, :func:`merge_calibrations` is the importable entry point —
mamma_pipeline.py uses it to convert each session's calibration on the fly.
"""

import argparse
import os
import sys

import cv2
import numpy as np
import yaml

# Camera output order used to match the example file. Any camera not listed
# here is appended afterwards in sorted order.
PREFERRED_ORDER = ["GB", "GF", "HA1", "HA2", "FC1", "FC2"]

# File names that are never camera-calibration files.
SKIP_EXTENSIONS = (".py", ".yaml", ".yml", ".md", ".txt", ".json", ".png",
                   ".jpg", ".jpeg", ".cfg", ".ini", ".sh")


def rotation_matrix_to_quaternion(rot):
    """Convert a 3x3 rotation matrix to a [w, x, y, z] quaternion.

    Uses the standard branch (Shepperd) method, matching the convention used by
    Eigen's Quaterniond(R). The result is normalized.
    """
    m = np.asarray(rot, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]

    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0          # s = 4 * w
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0   # s = 4 * x
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0   # s = 4 * y
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0   # s = 4 * z
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def read_calibration_file(path):
    """Read one OpenCV calibration file.

    Returns a dict with K, D, R, T as numpy arrays, or None if the file is not
    a valid camera-calibration document.
    """
    try:
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    except cv2.error:
        return None
    if not fs.isOpened():
        return None

    try:
        K = fs.getNode("K").mat()
        D = fs.getNode("D").mat()
        R = fs.getNode("R").mat()
        T = fs.getNode("T").mat()
    finally:
        fs.release()

    if K is None or R is None or T is None:
        return None

    return {
        "K": np.asarray(K, dtype=np.float64),
        "D": np.zeros((1, 5)) if D is None else np.asarray(D, dtype=np.float64),
        "R": np.asarray(R, dtype=np.float64),
        "T": np.asarray(T, dtype=np.float64),
    }


def discover_calibrations(input_dir, script_path):
    """Read every camera-calibration file found in input_dir.

    Returns {camera_name: calib_dict}. Non-calibration files are skipped.
    """
    calibs = {}
    for name in sorted(os.listdir(input_dir)):
        path = os.path.join(input_dir, name)
        if os.path.isdir(path):
            continue
        if os.path.realpath(path) == os.path.realpath(script_path):
            continue
        if name.startswith("."):
            continue
        if name.lower().endswith(SKIP_EXTENSIONS):
            continue

        calib = read_calibration_file(path)
        if calib is None:
            print(f"  skipping (not a calibration file): {name}", file=sys.stderr)
            continue
        calibs[name] = calib
    return calibs


def pose_world_to_camera(calib):
    """Build the 4x4 WORLD -> CAMERA homogeneous matrix from R, T."""
    M = np.eye(4)
    M[:3, :3] = calib["R"]
    M[:3, 3] = calib["T"].reshape(3)
    return M


def fmt_float(v):
    """Shortest round-trip decimal for a float (matches the example's style)."""
    return repr(float(v))


def fmt_float_list(values):
    return "[" + ", ".join(fmt_float(v) for v in values) + "]"


def fmt_int_list(values):
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def build_camera_block(name, calib, M_to_ref, resolution):
    """Produce the YAML text for a single camera entry."""
    K = calib["K"]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    d = calib["D"].reshape(-1)
    d4 = [d[i] if i < d.size else 0.0 for i in range(4)]   # k1, k2, p1, p2

    R_c2w = M_to_ref[:3, :3]
    t_c2w = M_to_ref[:3, 3]
    quat = rotation_matrix_to_quaternion(R_c2w)             # [w, x, y, z]

    lines = [
        f"  {name}:",
        "    camera_model: pinhole",
        "    distortion_model: radtan",
        f"    intrinsics: {fmt_float_list([fx, fy, cx, cy])}",
        f"    distortion_coeffs: {fmt_float_list(d4)}",
        f"    resolution: {fmt_int_list(resolution)}",
        f"    translation: {fmt_float_list(t_c2w)}",
        f"    rotation_quaternion: {fmt_float_list(quat)}",
    ]
    return "\n".join(lines)


def merge_calibrations(calibs, reference="HA2", resolution=(1280, 720)):
    """Merge {camera_name: calib_dict} into the final YAML document text.

    ``calibs`` values are dicts as returned by :func:`read_calibration_file`.
    Poses are re-expressed relative to ``reference`` (which becomes the
    identity pose). Raises ValueError if the reference camera is missing.
    """
    if reference not in calibs:
        raise ValueError(f"reference camera '{reference}' not found among "
                         f"{sorted(calibs)}")

    # WORLD -> CAMERA pose for every camera, in the files' common frame.
    M_w2c = {name: pose_world_to_camera(c) for name, c in calibs.items()}
    M_ref = M_w2c[reference]   # WORLD -> reference camera

    # CAMERA -> WORLD pose of each camera, expressed relative to the reference:
    #   camera C -> world(file frame) -> reference frame
    #   = M_ref @ inv(M_w2c[C])
    poses_to_ref = {}
    for name, M in M_w2c.items():
        if name == reference:
            # A frame relative to itself is exactly the identity pose.
            poses_to_ref[name] = np.eye(4)
        else:
            poses_to_ref[name] = M_ref @ np.linalg.inv(M)

    # Camera ordering: preferred list first, then any extras sorted.
    ordered = [c for c in PREFERRED_ORDER if c in calibs]
    ordered += sorted(c for c in calibs if c not in PREFERRED_ORDER)

    blocks = [build_camera_block(name, calibs[name], poses_to_ref[name],
                                 list(resolution))
              for name in ordered]
    text = "cameras:\n" + "\n".join(blocks) + "\n"

    # Sanity check: the document must round-trip through a YAML parser.
    parsed = yaml.safe_load(text)
    assert set(parsed["cameras"]) == set(calibs), "camera set mismatch after dump"

    return text


def main():
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)

    parser = argparse.ArgumentParser(
        description="Merge per-camera OpenCV calibration files into one YAML file.")
    parser.add_argument(
        "--input-dir", default=script_dir,
        help="Directory holding the per-camera calibration files "
             "(default: the directory of this script).")
    parser.add_argument(
        "--output", default=os.path.join(script_dir, os.pardir, "merged_calib.yaml"),
        help="Output YAML file (default: ../merged_calib.yaml next to the input dir).")
    parser.add_argument(
        "--reference", default="HA2",
        help="Camera used as the world reference frame (default: HA2).")
    parser.add_argument("--width", type=int, default=1280,
                        help="Image width in pixels (default: 1280).")
    parser.add_argument("--height", type=int, default=720,
                        help="Image height in pixels (default: 720).")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_path = os.path.abspath(args.output)

    if not os.path.isdir(input_dir):
        sys.exit(f"error: input directory does not exist: {input_dir}")

    print(f"Reading calibration files from: {input_dir}")
    calibs = discover_calibrations(input_dir, script_path)
    if not calibs:
        sys.exit("error: no calibration files found.")

    try:
        text = merge_calibrations(calibs, reference=args.reference,
                                  resolution=[args.width, args.height])
    except ValueError as e:
        sys.exit(f"error: {e}")

    with open(output_path, "w") as f:
        f.write(text)

    ordered = list(yaml.safe_load(text)["cameras"])
    print(f"Reference camera : {args.reference}")
    print(f"Cameras written  : {', '.join(ordered)}")
    print(f"Output written to: {output_path}")

    # Short summary of each camera's position in the reference frame.
    M_w2c = {name: pose_world_to_camera(c) for name, c in calibs.items()}
    M_ref = M_w2c[args.reference]
    print("\nCamera positions in the reference frame (x, y, z):")
    for name in ordered:
        p = (np.eye(4) if name == args.reference
             else M_ref @ np.linalg.inv(M_w2c[name]))[:3, 3]
        print(f"  {name:<5} [{p[0]: .4f}, {p[1]: .4f}, {p[2]: .4f}]")


if __name__ == "__main__":
    main()
