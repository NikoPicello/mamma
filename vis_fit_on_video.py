"""Overlay mamma SMPL-X mesh results on top of session videos.

Reads pred_vertices from verts_joints_body_id-*.npz (ma_3d output) and
projects onto video frames using raw per-camera OpenCV calibration files,
following the same approach as smplifyx-skeleton/vis_fit_on_video.py.

Usage:
    python vis_fit_on_video.py [--sid SID [SID ...]] [--aid AID [AID ...]] [--max-frames N] [--cams CAM [CAM ...]]

Outputs per (session, activity, camera):
    resources/mamma_results/<sid>/<activity>/vis/<cam>.mp4
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

MAMMA_ROOT   = os.path.dirname(os.path.abspath(__file__))
RESOURCES    = os.path.join(os.path.dirname(os.path.dirname(MAMMA_ROOT)), 'resources')
SESSIONS_DIR = os.path.join(RESOURCES, 'all_sessions')
CALIBS_DIR   = os.path.join(RESOURCES, 'calibs')
RESULTS_DIR  = os.path.join(RESOURCES, 'mamma_results')

BODY_MODEL_NPZ = os.path.join(
    MAMMA_ROOT, 'data', 'body_models', 'smplx_locked_head', 'smplx', 'SMPLX_NEUTRAL.npz')

CAM_MAP = {'GC': 'GB', 'HC': 'GF', 'Z1': 'FC1', 'Z2': 'FC2', 'N1': 'HA1', 'N2': 'HA2'}
ALL_CAMS = ['GF', 'GB', 'HA1', 'FC1', 'HA2', 'FC2']
CAM_FPS  = 25
FRAME_W, FRAME_H = 1280, 720
ALPHA = 0.75

PERSON_COLORS = {
    0: (100, 149, 237),
    1: (255, 127,  14),
}


def load_smplx_faces():
    d = np.load(BODY_MODEL_NPZ, allow_pickle=True)
    return np.asarray(d['f'], dtype=np.int32)


def read_calib_date(sid_path):
    data_file = os.path.join(sid_path, 'session_data.txt')
    if not os.path.isfile(data_file):
        return None
    with open(data_file) as f:
        lines = f.readlines()
    return lines[1][11:].strip()


def load_cam_dict(calib_dir):
    cams = {}
    for path in sorted(glob.glob(os.path.join(calib_dir, '*'))):
        stem = Path(path).stem
        cam_name = CAM_MAP.get(stem)
        if cam_name is None:
            continue
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        K = fs.getNode('K').mat()
        D = fs.getNode('D').mat()
        R = fs.getNode('R').mat()
        T = fs.getNode('T').mat()
        fs.release()
        if K is None or R is None or T is None:
            continue
        if D is None:
            D = np.zeros((1, 5), dtype=np.float64)
        cams[cam_name] = {
            'K': np.asarray(K, dtype=np.float64),
            'D': np.asarray(D, dtype=np.float64),
            'R': np.asarray(R, dtype=np.float64),
            'T': np.asarray(T, dtype=np.float64).reshape(3),
        }
    return cams


def load_predicted_vertices(result_dir):
    out = {}
    for path in sorted(glob.glob(os.path.join(result_dir, 'verts_joints_body_id-*.npz'))):
        stem = Path(path).stem
        bid = int(stem.split('body_id-')[-1]) if 'body_id-' in stem else 0
        d = np.load(path, allow_pickle=True)
        out[bid] = np.asarray(d['pred_vertices'], dtype=np.float64)
    return out


def render_frame(frame, verts_by_person, faces, cam, alpha=ALPHA, is_backview=False):
    K = cam['K']
    D = cam['D']
    R = cam['R']
    T = cam['T']
    rvec, _ = cv2.Rodrigues(R)

    overlay = frame.copy()
    for pid, vertices in sorted(verts_by_person.items()):
        cam_pts = vertices @ R.T + T.reshape(1, 3)
        z = cam_pts[:, 2]

        proj, _ = cv2.projectPoints(vertices, rvec, T.reshape(3, 1), K, D)
        proj = proj.reshape(-1, 2)

        face_z = z[faces]
        in_front = (face_z > 1e-3).all(axis=1)
        if not in_front.any():
            continue
        valid_faces = faces[in_front]

        finite = np.isfinite(proj).all(axis=1) & (np.abs(proj) < 1e5).all(axis=1)
        ok = finite[valid_faces].all(axis=1)
        valid_faces = valid_faces[ok]
        if valid_faces.size == 0:
            continue

        mean_z = face_z[in_front][ok].mean(axis=1)
        order = np.argsort(mean_z if is_backview else -mean_z)
        tri_pts = proj[valid_faces[order]].astype(np.int32)
        color = PERSON_COLORS.get(pid, (200, 200, 200))
        cv2.fillPoly(overlay, tri_pts, color)

    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def process_activity(sid, activity, sid_path, cam_dict, faces, cams_to_use, max_frames):
    result_dir = os.path.join(RESULTS_DIR, sid, activity)
    all_verts = load_predicted_vertices(result_dir)
    if not all_verts:
        print(f'[{sid}/{activity}] no pred_vertices found, skipping')
        return False

    n_frames = min(v.shape[0] for v in all_verts.values())
    if max_frames:
        n_frames = min(n_frames, max_frames)

    out_dir = os.path.join(result_dir, 'vis')
    os.makedirs(out_dir, exist_ok=True)

    any_ok = False
    for cam_name in cams_to_use:
        cam = cam_dict.get(cam_name)
        if cam is None:
            print(f'[{sid}/{activity}/{cam_name}] no calibration, skipping')
            continue

        vid_path = os.path.join(sid_path, activity, f'{cam_name}.mp4')
        if not os.path.isfile(vid_path):
            print(f'[{sid}/{activity}/{cam_name}] video not found, skipping')
            continue

        out_path = os.path.join(out_dir, f'{cam_name}.mp4')
        cap = cv2.VideoCapture(vid_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, CAM_FPS, (FRAME_W, FRAME_H))
        is_backview = cam_name == 'GB'

        print(f'[{sid}/{activity}/{cam_name}] rendering {n_frames} frames -> {out_path}')
        for fidx in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if frame.shape[:2] != (FRAME_H, FRAME_W):
                frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            verts_this_frame = {pid: v[fidx] for pid, v in all_verts.items()}
            frame = render_frame(frame, verts_this_frame, faces, cam,
                                 is_backview=is_backview)
            writer.write(frame)

        cap.release()
        writer.release()
        print(f'[{sid}/{activity}/{cam_name}] done')
        any_ok = True

    return any_ok


def main():
    p = argparse.ArgumentParser(description='Overlay mamma SMPL-X results on session videos')
    p.add_argument('--sid',        nargs='+', default=None)
    p.add_argument('--aid',        nargs='+', default=None)
    p.add_argument('--max-frames', type=int,  default=None)
    p.add_argument('--cams',       nargs='+', default=ALL_CAMS)
    args = p.parse_args()

    faces = load_smplx_faces()
    print(f'SMPL-X faces loaded: {faces.shape}')

    sid_dirs = sorted(d for d in glob.glob(os.path.join(RESULTS_DIR, '*'))
                      if os.path.isdir(d))
    if args.sid:
        sid_dirs = [d for d in sid_dirs if Path(d).name in args.sid]
    if not sid_dirs:
        sys.exit(f'No session results found under {RESULTS_DIR}')

    failures = []
    for sid_dir in sid_dirs:
        sid      = Path(sid_dir).name
        sid_path = os.path.join(SESSIONS_DIR, sid)

        calib_date = read_calib_date(sid_path)
        if calib_date is None:
            print(f'[{sid}] no session_data.txt, skipping')
            failures.append(sid)
            continue

        calib_dir = os.path.join(CALIBS_DIR, calib_date)
        if not os.path.isdir(calib_dir):
            print(f'[{sid}] calibration dir {calib_dir} not found, skipping')
            failures.append(sid)
            continue

        cam_dict = load_cam_dict(calib_dir)
        if not cam_dict:
            print(f'[{sid}] no cameras loaded from {calib_dir}, skipping')
            failures.append(sid)
            continue
        print(f'[{sid}] calibration {calib_date}, cameras: {sorted(cam_dict)}')

        act_dirs = sorted(d for d in glob.glob(os.path.join(sid_dir, '*'))
                          if os.path.isdir(d) and Path(d).name != 'vis')
        if args.aid:
            act_dirs = [d for d in act_dirs if Path(d).name in args.aid]

        for act_dir in act_dirs:
            activity = Path(act_dir).name
            if not glob.glob(os.path.join(act_dir, 'verts_joints_body_id-*.npz')):
                continue
            ok = process_activity(sid, activity, sid_path, cam_dict, faces,
                                  args.cams, args.max_frames)
            if not ok:
                failures.append(f'{sid}/{activity}')

    if failures:
        print(f'\nFailed: {failures}')
        sys.exit(1)
    print('\nAll done.')


if __name__ == '__main__':
    main()
