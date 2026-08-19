"""
Generate ma_vis overlay videos for already-completed MAMMA results.

Usage:
    python generate_vis.py [--sid SID [SID ...]] [--aid AID [AID ...]] [--max-frames N]

Arguments:
    --sid        Session id(s) to process (default: all with results)
    --aid        Activity id(s) to process (default: all with results)
    --max-frames Max frames to render per camera (default: all)

Outputs per (session, activity):
    resources/mamma_results/<sid>/<activity>/vis/overlay/<cam>.mp4
    resources/mamma_results/<sid>/<activity>/vis/preview.mp4
    resources/mamma_results/<sid>/<activity>/vis/scene.rrd

Requires that the session videos and mamma calibrations are still in place:
    resources/sessions/<sid>/<activity>/<cam>.mp4
    resources/calibs_mamma/<calib_date>.yaml
"""
import os
import sys
import glob
import argparse
import subprocess
from pathlib import Path

MAMMA_ROOT   = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MAMMA_ROOT)
import merge_calibs  # noqa: E402 (needed for read_calib_date)

RESOURCES    = os.path.join(os.path.dirname(os.path.dirname(MAMMA_ROOT)), 'resources')
SESSIONS_DIR = os.path.join(RESOURCES, 'sessions')
CALIBS_DIR   = os.path.join(RESOURCES, 'calibs_mamma')
RESULTS_DIR  = os.path.join(RESOURCES, 'mamma_results')

CAMS    = ['GF', 'GB', 'HA1', 'FC1', 'HA2', 'FC2']
CAM_FPS = 25


def read_calib_date(sid_path):
    data_file = os.path.join(sid_path, 'session_data.txt')
    if not os.path.isfile(data_file):
        return None
    with open(data_file) as f:
        lines = f.readlines()
    return lines[1][11:].strip()


def find_videos_dir(act_path):
    """Return the directory that contains <cam>.mp4 files."""
    for subdir in ('', 'videos'):
        d = os.path.join(act_path, subdir) if subdir else act_path
        if any(
            Path(v).stem in CAMS
            for v in glob.glob(os.path.join(d, '*.mp4'))
        ):
            return d
    return None


def run_vis(sid, activity, videos_dir, calib_fn, ma_3d_dir, out_path, max_frames):
    cmd = [
        sys.executable, '-m', 'visualization',
        '--seq-name',    activity,
        '--videos-dir',  videos_dir,
        '--calibration', calib_fn,
        '--cam-names',   *CAMS,
        '--ma-3d-dir',   ma_3d_dir,
        '--out-path',    out_path,
        '--fps',         str(CAM_FPS),
        '--rerun-light',          # no ma_2d output available
        '--cam-names-overlay', 'all',
    ]
    if max_frames:
        cmd += ['--overlay-max-frames', str(max_frames)]
    print(f"[{sid}/{activity}] running visualization")
    rc = subprocess.call(cmd, cwd=MAMMA_ROOT)
    if rc != 0:
        print(f"[{sid}/{activity}] visualization FAILED (rc={rc})")
        return False
    preview = os.path.join(out_path, activity, 'preview.mp4')
    print(f"[{sid}/{activity}] done → {preview}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('--sid',        nargs='+', default=None)
    p.add_argument('--aid',        nargs='+', default=None)
    p.add_argument('--max-frames', type=int,  default=None,
                   help='Max frames to render per camera (default: all)')
    args = p.parse_args()

    sid_dirs = sorted(d for d in glob.glob(os.path.join(RESULTS_DIR, '*'))
                      if os.path.isdir(d))
    if args.sid:
        sid_dirs = [d for d in sid_dirs if Path(d).name in args.sid]
    if not sid_dirs:
        sys.exit(f"No session results found under {RESULTS_DIR}")

    failures = []
    for sid_dir in sid_dirs:
        sid         = Path(sid_dir).name
        sid_path    = os.path.join(SESSIONS_DIR, sid)
        calib_date  = read_calib_date(sid_path)
        if calib_date is None:
            print(f"[{sid}] no session_data.txt, skipping")
            failures.append(sid)
            continue
        calib_fn = os.path.join(CALIBS_DIR, f'{calib_date}.yaml')
        if not os.path.isfile(calib_fn):
            print(f"[{sid}] calibration {calib_fn} not found, skipping")
            failures.append(sid)
            continue

        act_dirs = sorted(d for d in glob.glob(os.path.join(sid_dir, '*'))
                          if os.path.isdir(d) and Path(d).name != 'vis')
        if args.aid:
            act_dirs = [d for d in act_dirs if Path(d).name in args.aid]

        for act_dir in act_dirs:
            activity = Path(act_dir).name
            # skip ply/ or other non-activity subdirs
            if not glob.glob(os.path.join(act_dir, 'verts_joints_body_id-*.npz')):
                continue

            act_session_path = os.path.join(sid_path, activity)
            videos_dir = find_videos_dir(act_session_path)
            if videos_dir is None:
                print(f"[{sid}/{activity}] no videos found under {act_session_path}, skipping")
                failures.append(f'{sid}/{activity}')
                continue

            # ma_3d_dir must be the parent of the seq folder
            # (pipeline reads ma_3d_dir / seq_name / verts_joints*.npz)
            ma_3d_dir = sid_dir
            out_path  = os.path.join(act_dir, 'vis')

            ok = run_vis(sid, activity, videos_dir, calib_fn,
                         ma_3d_dir, out_path, args.max_frames)
            if not ok:
                failures.append(f'{sid}/{activity}')

    if failures:
        print(f"\nFailed: {failures}")
        sys.exit(1)
    print("\nAll done.")


if __name__ == '__main__':
    main()
