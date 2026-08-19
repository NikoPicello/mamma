"""
MAMMA pipeline — run the full ma_cap → ma_masks → ma_2d → ma_3d chain for
every session in resources/sessions and collect the ma_3d fit results under
resources/mamma_results/<session_id>/<activity>/.

Uses the hupba_batch preset (hupba.yaml minus all visualization work). Run
from the mamma conda env:

    conda run -n mamma python mamma_pipeline.py

Expected resources layout (same convention as wilor/3ddfa pipelines):
    resources/sessions/<sid>/session_data.txt      — line 2 holds the calib date
    resources/sessions/<sid>/<activity>/<CAM>.mp4  — or .../<activity>/videos/<CAM>.mp4
    resources/calibs/<calib_date>/<RAW_CAM>.yml    — per-camera OpenCV K/D/R/T files
                                                     (raw names: GC, HC, Z1, Z2, N1, N2)

mamma-format calibrations are generated on demand with merge_calibs.py (raw
camera names remapped via cam_map, poses re-expressed relative to HA2) and
cached at resources/calibs_mamma/<calib_date>.yaml — delete a file there to
force regeneration.

Results copied per (session, activity):
    smplx_params_body_id-XX.npz, verts_joints_body_id-XX.npz,
    run_args.json, run_config.yaml

Long sequences (> CHUNK_SIZE frames) are split into chunks, each run as a
separate pipeline call with --start/--end frame limits, then merged.

Intermediate step outputs live in resources/mamma_work and are kept by
default even after a session's results are copied successfully, so a
(session, activity) whose results ever need regenerating/inspecting doesn't
require re-running the whole ma_cap→ma_masks→ma_2d→ma_3d chain from raw
video (delete them after a successful copy with --clean-work).
Already-completed (session, activity) pairs are skipped unless --force.

Sessions are processed in parallel, one GPU per session at a time (--gpus;
default: autodetected via nvidia-smi). Per-session pipeline output goes to
resources/mamma_work/logs/<session_id>_<activity>_<tag>.log instead of the
console, which stays reserved for one-line status updates per session.
"""
import os, sys
import glob
import json
import queue
import shutil
import argparse
import threading
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

MAMMA_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MAMMA_ROOT)
import merge_calibs

cam_map = {
  'GC' : 'GB',
  'HC' : 'GF',
  'Z1' : 'FC1',
  'Z2' : 'FC2',
  'N1' : 'HA1',
  'N2' : 'HA2'
}

CAMS       = ['GF', 'GB', 'HA1', 'FC1', 'HA2', 'FC2']
CAM_FPS    = 25
CALIB_REF  = 'HA2'   # reference camera: identity pose in the merged calibration
RESOLUTION = (1280, 720)
OUT_TAG    = 'batch'
PRESET     = os.path.join(MAMMA_ROOT, 'configs/examples/presets/hupba_batch.yaml')

# Max frames per pipeline run. Sequences longer than this are split into
# chunks and merged afterwards. Set to 0 to disable chunking.
CHUNK_SIZE = 500

# Consecutive chunks overlap by this many frames (e.g. 0-500, 450-950,
# 900-1400, ...) so each chunk after the first gets CHUNK_OVERLAP frames of
# real run-up instead of a cold start at its first frame, for continuity
# across the chunk boundary. At merge time the earlier chunk's estimate wins
# for the shared frames (see merge_npz_files): each chunk after the first has
# its own head (the overlap it re-computed) trimmed off before concatenating.
CHUNK_OVERLAP = 50

activities = ['animals_task', 'gaze_task', 'ghost_task', 'lego_task', 'talk_task']
activities = ['lego_task']


def fmt_duration(seconds):
  seconds = int(round(seconds))
  h, rem = divmod(seconds, 3600)
  m, s = divmod(rem, 60)
  if h:
    return f"{h}h{m:02d}m{s:02d}s"
  if m:
    return f"{m}m{s:02d}s"
  return f"{s}s"


def read_calib_date(sid_path):
  session_data = os.path.join(sid_path, 'session_data.txt')
  if not os.path.isfile(session_data):
    return None
  with open(session_data) as f:
    lines = f.readlines()
  return lines[1][11:].strip()


def ensure_mamma_calibration(raw_calib_dir, target_fn):
  """Build the merged mamma-format calibration for one calib date.

  Reads the per-camera OpenCV K/D/R/T files (raw camera names) from
  raw_calib_dir, remaps names via cam_map, merges them relative to CALIB_REF
  and writes target_fn. Cached: an existing target_fn is reused as-is.
  Returns True when target_fn is available.
  """
  if os.path.isfile(target_fn):
    return True
  if not os.path.isdir(raw_calib_dir):
    print(f"  missing raw calibration dir {raw_calib_dir}")
    return False

  calibs = {}
  for path in sorted(glob.glob(os.path.join(raw_calib_dir, '*'))):
    stem = Path(path).stem
    name = cam_map.get(stem, stem if stem in CAMS else None)
    if name is None:
      continue
    calib = merge_calibs.read_calibration_file(path)
    if calib is None:
      print(f"  skipping (not a calibration file): {os.path.basename(path)}")
      continue
    calibs[name] = calib

  missing = [c for c in CAMS if c not in calibs]
  if missing:
    print(f"  incomplete calibration in {raw_calib_dir}: missing {missing}")
    return False

  text = merge_calibs.merge_calibrations(calibs, reference=CALIB_REF,
                                         resolution=RESOLUTION)
  os.makedirs(os.path.dirname(target_fn), exist_ok=True)
  # Write-then-rename: two sessions sharing a calib_date may call this
  # concurrently (one process each, launched by a parallel runner); a plain
  # open(target_fn, 'w') would let a sibling's os.path.isfile() check above
  # see a truncated/partial file mid-write. os.rename is atomic on the same
  # filesystem, so target_fn only ever appears fully-formed or not at all.
  tmp_fn = f"{target_fn}.tmp-{os.getpid()}"
  with open(tmp_fn, 'w') as f:
    f.write(text)
  os.replace(tmp_fn, target_fn)
  print(f"  merged calibration written → {target_fn}")
  return True


def find_videos(act_path):
  """Return (videos_subdir, {cam: path}) for an activity folder.

  Handles both layouts: videos directly in the activity folder, or inside
  a videos/ subfolder (the layout mamma's example sessions use).
  """
  vids = {Path(v).stem: v for v in glob.glob(os.path.join(act_path, '*.mp4'))}
  vids = {c: v for c, v in vids.items() if c in CAMS}
  if vids:
    return vids
  return None


def activity_done(results_path):
  return bool(glob.glob(os.path.join(results_path, 'smplx_params_body_id-*.npz')))


def copy_results(work_seq_dir, results_path):
  os.makedirs(results_path, exist_ok=True)
  copied = 0
  for pattern in ('*.npz', 'run_args.json', 'run_config.yaml'):
    for src in glob.glob(os.path.join(work_seq_dir, pattern)):
      shutil.copy2(src, os.path.join(results_path, os.path.basename(src)))
      copied += 1
  return copied


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

def get_frame_count(video_path):
  """Return number of frames in video_path using ffprobe."""
  r = subprocess.run(
    ['ffprobe', '-v', 'quiet', '-select_streams', 'v:0',
     '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', video_path],
    capture_output=True, text=True,
  )
  n = r.stdout.strip()
  if n.isdigit():
    return int(n)
  # fallback: duration × fps (some containers don't store nb_frames)
  r = subprocess.run(
    ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
     '-of', 'csv=p=0', video_path],
    capture_output=True, text=True,
  )
  try:
    return int(float(r.stdout.strip()) * CAM_FPS)
  except (ValueError, TypeError):
    return 0


def write_chunk_preset(start_frame, end_frame, out_path):
  """Write hupba_batch.yaml with global.start_frame/end_frame added."""
  import yaml
  with open(PRESET) as f:
    cfg = yaml.safe_load(f)
  cfg.setdefault('global', {})
  cfg['global']['start_frame'] = int(start_frame)
  cfg['global']['end_frame']   = int(end_frame)
  with open(out_path, 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)


def merge_npz_files(paths, out_path, head_trims=None):
  """Concatenate NPZ files along the time axis and save to out_path.

  head_trims[i] leading frames are dropped from chunk i's time-axis arrays
  before concatenating -- the CHUNK_OVERLAP frames that chunk i re-computed
  and chunk i-1 already covers, so the earlier chunk's estimate wins for the
  frames both chunks share instead of duplicating them. head_trims[0] should
  be 0 (nothing precedes the first chunk). Defaults to no trimming.
  """
  import numpy as np
  chunk_data = [np.load(p, allow_pickle=True) for p in paths]
  keys = list(chunk_data[0].keys())
  if head_trims is None:
    head_trims = [0] * len(chunk_data)
  # Infer N_frames per chunk: the largest shape[0] among multi-row arrays.
  n_per_chunk = [
    max((c[k].shape[0] for k in keys if c[k].ndim >= 1 and c[k].shape[0] > 1), default=1)
    for c in chunk_data
  ]
  merged = {}
  for k in keys:
    raw = [c[k] for c in chunk_data]
    is_time = all(a.ndim >= 1 and a.shape[0] == n for a, n in zip(raw, n_per_chunk))
    if is_time:
      trimmed = [a[t:] if t else a for a, t in zip(raw, head_trims)]
      merged[k] = np.concatenate(trimmed, axis=0)
    else:
      merged[k] = raw[0]
  np.savez(out_path, **merged)


def merge_chunk_work_dirs(chunk_work_dirs, results_path, chunks):
  """Merge per-chunk ma_3d results into results_path. Returns file count.

  `chunks` gives each chunk_work_dirs[i]'s (start, end) frame range, same
  order/length, so the CHUNK_OVERLAP frames a later chunk shares with the one
  before it can be trimmed off before concatenating (see merge_npz_files).
  Trims are computed from whichever chunks actually have a file for a given
  body id/prefix, not blindly by position, since not every body id
  necessarily appears in every chunk.
  """
  os.makedirs(results_path, exist_ok=True)
  # Collect body ids from the first non-empty chunk dir.
  body_ids = []
  for d in chunk_work_dirs:
    hits = glob.glob(os.path.join(d, 'verts_joints_body_id-*.npz'))
    if hits:
      body_ids = [Path(p).stem.split('body_id-')[-1] for p in sorted(hits)]
      break

  merged = 0
  for bid in body_ids:
    for prefix in ('verts_joints', 'smplx_params'):
      present = [(i, os.path.join(d, f'{prefix}_body_id-{bid}.npz'))
                 for i, d in enumerate(chunk_work_dirs)]
      present = [(i, p) for i, p in present if os.path.exists(p)]
      if not present:
        continue
      out = os.path.join(results_path, f'{prefix}_body_id-{bid}.npz')
      if len(present) == 1:
        shutil.copy2(present[0][1], out)
      else:
        head_trims = [0]
        for k in range(1, len(present)):
          prev_end = chunks[present[k - 1][0]][1]
          start_k  = chunks[present[k][0]][0]
          head_trims.append(max(0, prev_end - start_k))
        merge_npz_files([p for _, p in present], out, head_trims)
      merged += 1

  # Copy run metadata from the first chunk dir.
  for pattern in ('run_args.json', 'run_config.yaml'):
    for src in glob.glob(os.path.join(chunk_work_dirs[0], pattern)):
      shutil.copy2(src, os.path.join(results_path, os.path.basename(src)))

  return merged


def main():
  parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
  parser.add_argument('--sessions', nargs='+', default=None,
                      help='Session ids to run (default: all under resources/sessions)')
  parser.add_argument('--force', action='store_true',
                      help='Re-run (session, activity) pairs that already have results')
  parser.add_argument('--clean-work', action='store_true',
                      help='Delete intermediate step outputs in resources/mamma_work '
                           'after a session/activity\'s results are copied successfully '
                           '(default: keep them)')
  parser.add_argument('--list-sessions', action='store_true',
                      help='Print matching session ids (one per line, applying '
                           '--sessions if given) and exit — no processing. '
                           'Lets an external parallel-launcher script discover '
                           'sessions without duplicating the path logic below.')
  args = parser.parse_args()
  run_start = time.perf_counter()

  main_path = '/'.join(MAMMA_ROOT.split('/')[:-2]) + '/'
  resources_path = os.path.join(main_path, 'resources')
  raw_calibs_path = os.path.join(resources_path, 'calibs')
  calibs_path    = os.path.join(resources_path, 'calibs_mamma')
  sessions_path  = os.path.join(resources_path, 'sessions')
  out_path       = os.path.join(resources_path, 'mamma_results')
  work_path      = os.path.join(resources_path, 'mamma_work')
  captures_path  = os.path.join(work_path, 'captures')
  presets_path   = os.path.join(work_path, 'presets')

  os.makedirs(out_path, exist_ok=True)
  os.makedirs(captures_path, exist_ok=True)
  os.makedirs(presets_path, exist_ok=True)

  sid_paths = sorted(glob.glob(sessions_path + '/*'))
  sid_paths = [p for p in sid_paths if os.path.isdir(p)]
  if args.sessions:
    sid_paths = [p for p in sid_paths if Path(p).stem in args.sessions]

  if args.list_sessions:
    # SESSION: prefix, not a bare id per line: some `micromamba run -n mamma`
    # setups print an activation-hook banner (e.g. an nvcc --version dump)
    # to stdout ahead of anything the script prints, which a caller doing
    # `mapfile -t SESSIONS < <(... --list-sessions)` would otherwise
    # silently swallow as bogus "session ids". The marker lets such a
    # caller grep it back out regardless of what noise precedes it.
    for p in sid_paths:
      print(f"SESSION:{Path(p).stem}")
    return

  failures = []
  for sid_path in sid_paths:
    session_id = Path(sid_path).stem
    session_start = time.perf_counter()

    calib_date = read_calib_date(sid_path)
    if calib_date is None:
      print(f"[{session_id}] no session_data.txt, skipping")
      failures.append(session_id)
      print(f"[{session_id}] session done in {fmt_duration(time.perf_counter() - session_start)}")
      continue
    calib_fn = os.path.join(calibs_path, f"{calib_date}.yaml")
    print(f"[{session_id}] calibration {calib_date}")
    if not ensure_mamma_calibration(os.path.join(raw_calibs_path, calib_date), calib_fn):
      print(f"[{session_id}] no usable calibration, skipping")
      failures.append(session_id)
      print(f"[{session_id}] session done in {fmt_duration(time.perf_counter() - session_start)}")
      continue

    session_ok = True
    for activity in activities:
      act_path = os.path.join(sid_path, activity)
      if not os.path.isdir(act_path):
        continue

      results_path = os.path.join(out_path, session_id, activity)
      if not args.force and activity_done(results_path):
        print(f"[{session_id}/{activity}] results present, skipping")
        continue

      vids = find_videos(act_path)
      if not vids:
        print(f"[{session_id}/{activity}] no camera videos found, skipping")
        continue
      missing = [c for c in CAMS if c not in vids]
      if missing:
        print(f"[{session_id}/{activity}] WARNING: missing cameras {missing}")

      # Determine chunk ranges, each overlapping the previous by CHUNK_OVERLAP
      # frames (e.g. 0-500, 450-950, 900-1400, ...).
      any_vid    = next(iter(vids.values()))
      n_frames   = get_frame_count(any_vid) if CHUNK_SIZE > 0 else 0
      if CHUNK_SIZE > 0 and n_frames > CHUNK_SIZE:
        stride = CHUNK_SIZE - CHUNK_OVERLAP
        chunks = []
        start = 0
        while True:
          end = min(start + CHUNK_SIZE, n_frames)
          chunks.append((start, end))
          if end >= n_frames:
            break
          start += stride
        print(f"[{session_id}/{activity}] {n_frames} frames → {len(chunks)} chunks of "
              f"{CHUNK_SIZE} (overlap {CHUNK_OVERLAP})")
      else:
        chunks = [(None, None)]  # single run, no frame limit

      # Run one pipeline call per chunk.
      chunk_tags      = []
      chunk_work_dirs = []
      chunk_failed    = False
      for ci, (start, end) in enumerate(chunks):
        tag = OUT_TAG if len(chunks) == 1 else f"{OUT_TAG}_c{ci:02d}"
        chunk_tags.append(tag)

        capture = {
          'capture_root':  sid_path,
          'calib':         calib_fn,
          'cam_fps':       CAM_FPS,
          'cams':          CAMS,
          'sequences':     {'000': {'name': activity}},
          'videos_subdir': '.',
        }
        cap_fn = os.path.join(captures_path, f"{session_id}_{tag}.json")
        with open(cap_fn, 'w') as f:
          json.dump(capture, f, indent=2)

        if start is None:
          preset_fn = PRESET
        else:
          # session_id in the filename: concurrent sessions (e.g. launched
          # one-per-GPU by a parallel runner) can land on identical chunk
          # boundaries and would otherwise overwrite each other's preset.
          preset_fn = os.path.join(presets_path, f"{session_id}_chunk_{start}_{end}.yaml")
          write_chunk_preset(start, end, preset_fn)

        cmd = [sys.executable, '-m', 'inference', 'run',
               '--cfg', preset_fn, '--capture', cap_fn,
               '--dataset-name', session_id,
               '--out-tag', tag, '--out-dir', work_path, '-v']
        if args.force:
          cmd.append('--force')

        label = f"{session_id}/{activity}" + (f" chunk {ci}/{len(chunks)-1} [{start}:{end}]"
                                               if start is not None else "")
        print(f"[{label}] running: {' '.join(cmd)}")
        batch_start = time.perf_counter()
        rc = subprocess.call(cmd, cwd=MAMMA_ROOT)
        batch_elapsed = fmt_duration(time.perf_counter() - batch_start)
        if rc != 0:
          print(f"[{label}] pipeline FAILED (rc={rc}) after {batch_elapsed}; work dir kept for resume")
          chunk_failed = True
          break
        print(f"[{label}] batch done in {batch_elapsed}")

        chunk_work_dirs.append(
          os.path.join(work_path, 'ma_3d', tag, session_id, activity)
        )

      if chunk_failed:
        session_ok = False
        failures.append(session_id)
        continue

      # Merge chunks and copy results.
      if len(chunk_work_dirs) == 1:
        n = copy_results(chunk_work_dirs[0], results_path)
      else:
        n = merge_chunk_work_dirs(chunk_work_dirs, results_path, chunks)

      if n == 0:
        print(f"[{session_id}/{activity}] no ma_3d results found")
        session_ok = False
        failures.append(session_id)
        continue
      print(f"[{session_id}/{activity}] {n} result files → {results_path}")

      # Clean up work dirs for this activity -- opt-in only (see --clean-work);
      # by default they're left in place once results are confirmed present.
      if args.clean_work:
        for tag in chunk_tags:
          for step in ('ma_cap', 'ma_masks', 'ma_2d', 'ma_3d'):
            shutil.rmtree(os.path.join(work_path, step, tag, session_id), ignore_errors=True)

    if not session_ok and session_id not in failures:
      failures.append(session_id)

    print(f"[{session_id}] session done in {fmt_duration(time.perf_counter() - session_start)}")

  print(f"\ndone: {len(sid_paths) - len(failures)}/{len(sid_paths)} sessions ok "
        f"(total {fmt_duration(time.perf_counter() - run_start)})")
  if failures:
    print(f"failed/skipped sessions: {sorted(set(failures))}")
    sys.exit(1)


if __name__ == '__main__':
  main()
