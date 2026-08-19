#!/usr/bin/env python3
"""Convert MAMMA fit output (smplx_params_body_id-NN.npz) to the KIT-AMASS .npz format.

`run_ma_3d.py` writes one `smplx_params_body_id-NN.npz` per tracked person to
each sequence's output dir (see `mamma_pipeline.py`), stacking every frame into
single (F, ...) arrays already. KIT-AMASS wants that same data as a stageii
.npz with these keys:

    trans        (F, 3)    root translation, meters
    poses        (F, 165)  [root_orient(3) | pose_body(63) | pose_jaw(3)
                            | pose_eye(6) | pose_hand(90)]
    betas        (16,)     shape coefficients (constant across the sequence)
    root_orient  (F, 3)
    pose_body    (F, 63)
    pose_jaw     (F, 3)
    pose_eye     (F, 6)    [leye(3) | reye(3)]
    pose_hand    (F, 90)   [left(45) | right(45)]
    gender / surface_model_type / mocap_frame_rate / mocap_time_length / num_betas

`smplx_pose` is already laid out in exactly that 165-d order (see the
`_LHAND`/`_RHAND` slices `export_blender.py` uses on the same file), so this is
mostly a straight split, not a re-fit. Two things it does that a pure split
wouldn't:

  * Hand-mean baking: MAMMA fits with `flat_hand_mean=False` (the relaxed
    SMPL-X mean, stamped as `smplx_export_flat_hand_mean`), so `pose_hand` is
    stored *relative* to that mean. KIT-AMASS/AMASS consumers assume absolute
    axis-angle (flat_hand_mean=True convention), so by default this bakes the
    mean in, the same way `export_blender.py` does for its Blender npz. Pass
    `--no-bake-hand-mean` to keep the raw relative values instead.
  * fps: MAMMA captures are a constant 25 fps; not stored in
    smplx_params_body_id-NN.npz itself, so it defaults to 25.0 here
    (override with --fps if a given session differs).

Not carried over (mamma-specific, no KIT-AMASS counterpart): per-vertex
`triangulated_3d_pts`, `smplx_contact`, `smplx_floor_contact`.

Not handled: fits made with `use_v_template: True` (a personalized template
instead of betas) — betas alone won't reconstruct those shapes. All sessions
seen so far use `use_v_template: False`.

Usage:
    # one file
    python export_kit_amass.py smplx_params_body_id-00.npz --out lego_bodyID-00_stageii.npz

    # whole sequence dir (exports every body_id found)
    python export_kit_amass.py /home/hupba_ws/resources/mamma_results/002003/lego

    # one body from a sequence dir, custom fps
    python export_kit_amass.py /home/hupba_ws/resources/mamma_results/002003/lego \\
        --body-id 00 --fps 25
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re

import numpy as np

log = logging.getLogger("export_kit_amass")

# Pose-vector slices (SMPL-X, 165 axis-angle) -- matches export_blender.py.
_ROOT = slice(0, 3)
_BODY = slice(3, 66)
_JAW = slice(66, 69)
_EYE = slice(69, 75)
_LHAND = slice(75, 120)
_RHAND = slice(120, 165)


def _scalar(data, key, default=None):
    """Read a 0-d scalar (str/bool/int) stamped in the npz, with a default if absent."""
    if key not in getattr(data, "files", []):
        return default
    v = data[key]
    try:
        return v.item()
    except Exception:
        return v


def _hand_means(smplx_models_dir, gender):
    """Relaxed hand-mean pose straight from the SMPL-X model .npz (no smplx/torch needed)."""
    path = os.path.join(smplx_models_dir, "smplx", f"SMPLX_{gender.upper()}.npz")
    if not os.path.isfile(path):
        raise SystemExit(f"SMPL-X model not found: {path}")
    with np.load(path, allow_pickle=True) as d:
        lhm = np.asarray(d["hands_meanl"], dtype=np.float32).reshape(-1)
        rhm = np.asarray(d["hands_meanr"], dtype=np.float32).reshape(-1)
    return lhm, rhm


def _find_smplx_models_dir(seq_dir):
    """Recover the smplx_models path mamma_pipeline used, from run_args.json next to the fit."""
    run_args = os.path.join(seq_dir, "run_args.json")
    if os.path.isfile(run_args):
        with open(run_args) as f:
            args = json.load(f)
        p = args.get("smplx_models")
        if p and os.path.isdir(p):
            return p
    return None


def convert(params_path, out_path, fps, bake_hand_mean, smplx_models_dir, num_betas_override):
    with np.load(params_path, allow_pickle=True) as d:
        pose = np.asarray(d["smplx_pose"], dtype=np.float32)          # (F,165)
        betas0 = np.asarray(d["smplx_betas"], dtype=np.float32).reshape(-1)
        trans = np.asarray(d["smplx_translation"], dtype=np.float32)  # (F,3)
        model_type = _scalar(d, "smplx_export_model_type", "smplx")
        gender = str(_scalar(d, "smplx_export_gender", "neutral"))
        flat_hand_mean = bool(_scalar(d, "smplx_export_flat_hand_mean", False))
        num_betas = int(_scalar(d, "smplx_export_num_betas", betas0.shape[0]))

    if model_type != "smplx":
        raise SystemExit(f"{params_path}: unsupported model_type {model_type!r} (only smplx)")
    if pose.ndim != 2 or pose.shape[1] != 165:
        raise SystemExit(f"{params_path}: expected (F,165) smplx_pose, got {pose.shape}")

    F = pose.shape[0]
    poses = pose.copy()

    baked = False
    if bake_hand_mean and not flat_hand_mean:
        if smplx_models_dir is None:
            raise SystemExit(
                f"{params_path}: fit used flat_hand_mean=False (relaxed hand pose), so "
                "baking the mean into pose_hand needs the SMPL-X model files. Pass "
                "--smplx-models-dir (couldn't auto-discover it from run_args.json), or "
                "pass --no-bake-hand-mean to keep the raw relative values -- NOT what "
                "AMASS-style consumers expect.")
        lhm, rhm = _hand_means(smplx_models_dir, gender)
        poses[:, _LHAND] += lhm
        poses[:, _RHAND] += rhm
        baked = True
        log.info("baked relaxed hand mean into pose_hand (fit used flat_hand_mean=False)")

    root_orient = poses[:, _ROOT]
    pose_body = poses[:, _BODY]
    pose_jaw = poses[:, _JAW]
    pose_eye = poses[:, _EYE]
    pose_hand = poses[:, _LHAND.start:_RHAND.stop]

    nb = num_betas_override or num_betas
    betas = np.zeros((nb,), dtype=np.float32)
    betas[:min(nb, betas0.shape[0])] = betas0[:nb]

    payload = dict(
        gender=gender,
        surface_model_type="smplx",
        mocap_frame_rate=np.float64(fps),
        mocap_time_length=np.float64(F) / np.float64(fps),
        trans=trans,
        poses=poses,
        betas=betas,
        num_betas=np.int64(nb),
        root_orient=root_orient,
        pose_body=pose_body,
        pose_jaw=pose_jaw,
        pose_eye=pose_eye,
        pose_hand=pose_hand,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    np.savez(out_path, **payload)

    print(f"Wrote {out_path}")
    print(f"  frames F = {F}   fps = {fps}   duration = {F / fps:.3f}s")
    print(f"  gender = {gender}   num_betas = {nb}   hand-mean baked = {baked}")
    print(f"  poses {poses.shape}  trans {trans.shape}  "
          f"pose_hand {pose_hand.shape}  betas {betas.shape}")
    return out_path


def _resolve_inputs(path, body_id):
    """Accept a smplx_params_body_id-NN.npz file, or a sequence dir holding one or more."""
    if os.path.isdir(path):
        pattern = (f"smplx_params_body_id-{body_id}.npz" if body_id
                   else "smplx_params_body_id-*.npz")
        found = sorted(glob.glob(os.path.join(path, pattern)))
        if not found:
            raise SystemExit(f"No {pattern} under {path}")
        return found
    if not os.path.isfile(path):
        raise SystemExit(f"Input not found: {path}")
    return [path]


def _default_out_path(params_path):
    seq_dir = os.path.dirname(os.path.abspath(params_path))
    seq_name = os.path.basename(seq_dir) or "sequence"
    m = re.search(r"body_id-(\d+)", os.path.basename(params_path))
    stem = f"{seq_name}_bodyID-{m.group(1)}_stageii.npz" if m else f"{seq_name}_stageii.npz"
    return os.path.join(seq_dir, stem)


def main():
    ap = argparse.ArgumentParser(
        description="Convert MAMMA smplx_params_body_id-NN.npz -> KIT-AMASS stageii .npz")
    ap.add_argument("input",
                    help="smplx_params_body_id-NN.npz file, or a sequence dir "
                         "(e.g. mamma_results/<session>/<seq>) holding one or more")
    ap.add_argument("--body-id", default=None,
                    help="restrict to one body id, e.g. '00' (default: every body "
                         "found in the dir)")
    ap.add_argument("-o", "--out", default=None,
                    help="output .npz for a single input, or an output dir when "
                         "converting a whole sequence dir. Default: alongside the "
                         "input, named <seq>_bodyID-<NN>_stageii.npz")
    ap.add_argument("--fps", type=float, default=25.0,
                    help="mocap frame rate (Hz); not stored in the fit. MAMMA "
                         "captures are 25 fps (default 25.0).")
    ap.add_argument("--num-betas", type=int, default=None,
                    help="override beta count in the output (default: the count "
                         "stamped in the fit, normally 16)")
    ap.add_argument("--smplx-models-dir", default=None,
                    help="folder containing smplx/SMPLX_<GENDER>.npz, for baking "
                         "the relaxed hand mean. Default: auto-discovered from "
                         "run_args.json next to the input.")
    ap.add_argument("--no-bake-hand-mean", dest="bake_hand_mean", action="store_false",
                    help="keep pose_hand relative to the fit's own hand-mean "
                         "convention instead of baking it to absolute (KIT-AMASS "
                         "assumes absolute).")
    ap.set_defaults(bake_hand_mean=True)
    ap.add_argument("-v", "--verbose", action="count", default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose == 0 else logging.DEBUG,
                        format="%(levelname)s %(name)s: %(message)s")

    inputs = _resolve_inputs(args.input, args.body_id)

    smplx_models_dir = args.smplx_models_dir
    if smplx_models_dir is None:
        probe_dir = args.input if os.path.isdir(args.input) else os.path.dirname(
            os.path.abspath(args.input))
        smplx_models_dir = _find_smplx_models_dir(probe_dir)
        if smplx_models_dir:
            log.info("auto-discovered --smplx-models-dir from run_args.json: %s",
                     smplx_models_dir)

    out_is_dir = args.out is not None and (len(inputs) > 1 or os.path.isdir(args.out))
    if out_is_dir:
        os.makedirs(args.out, exist_ok=True)

    for params_path in inputs:
        if args.out is None:
            out_path = _default_out_path(params_path)
        elif out_is_dir:
            out_path = os.path.join(args.out, os.path.basename(_default_out_path(params_path)))
        else:
            out_path = args.out

        convert(params_path, out_path, args.fps, args.bake_hand_mean,
                smplx_models_dir, args.num_betas)


if __name__ == "__main__":
    main()
