#!/usr/bin/env python3
"""Run mamma_pipeline.py across many sessions, one per truly-idle GPU.

Replaces the earlier run_parallel_sessions.sh with the same job (copy a
candidate session in, run it pinned to one GPU, clean up on success) but as
a small in-process pool instead of a bash FIFO-token dance.

Run this from inside the container, from the already-activated mamma conda
env (e.g. `python run_parallel_sessions.py ...`) -- each per-session
subprocess is launched with the same interpreter (sys.executable), not a
fresh env activation, so the env this script itself runs under is the env
mamma_pipeline.py runs under too.

Resource layout (resources/ is a sibling of scripts/, same as mamma_pipeline.py):
    resources/all_sessions/<sid>   the full dataset (big, separately-mounted pool)
    resources/sessions/<sid>       local scratch mamma_pipeline.py actually reads
                                    from; sessions currently staged/in-progress live
                                    here
    resources/mamma_results/<sid>  pipeline output; a session with output here
                                    already exists is treated as done and skipped

Per session: copy session_data.txt and the ACTIVITIES_TO_STAGE activity folders
(just 'lego' for now -- see the constant) from resources/all_sessions/<sid> into
resources/sessions/<sid> -- not the whole session dir, since the other activity
folders can be many GB of video mamma_pipeline.py isn't even looking at (see its
own `activities = ['lego']` override). Staging is per-item idempotent, so a
retry after a partial/failed stage only copies what's still missing. Then run
`mamma_pipeline.py --sessions <sid>` with CUDA_VISIBLE_DEVICES pinned to one
GPU, and on success remove resources/sessions/<sid> entirely (freeing local
scratch space). A failed run's staged copy is left in place so a re-run picks
it up without re-copying.

"Free GPU" means zero processes on it right now (any user, any container --
checked via `nvidia-smi --query-compute-apps`), not just low utilization. The
pool re-checks this continuously: as soon as a GPU has no session of ours *and*
nvidia-smi reports it idle, the next candidate is copied and started on it --
no waiting for the whole batch to finish. GPUs we've already claimed are
tracked in-process so a not-yet-CUDA-initialized subprocess can't be
double-booked during its startup lag.

With explicit session ids on the command line, the candidate list is fixed and
the script exits once they're all done. With no ids, it auto-discovers
candidates from resources/all_sessions and keeps re-scanning for newly
arrived ones, so it runs indefinitely (Ctrl-C to stop; a session already
mid-run finishes before the process exits).

Usage:
    python run_parallel_sessions.py                  # watch all_sessions forever
    python run_parallel_sessions.py 000000 004096     # just these, then exit
    python run_parallel_sessions.py --gpus 0,1,2,3    # restrict the GPU whitelist
    python run_parallel_sessions.py --mamma-args --force
    python run_parallel_sessions.py --dry-run          # log planned actions only

--mamma-args grabs every token after it (argparse REMAINDER), so it must come
LAST -- session ids or other flags after it are swallowed as mamma_pipeline.py
args instead. Put session ids first: `... 000000 004096 --mamma-args --force`.

Logs: ./run_logs/<run_id>/<session_id>.log (one per session attempt), plus a
summary.tsv of "<session_id>\t<exit_code>" lines.
"""
from __future__ import annotations

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

MAMMA_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(MAMMA_ROOT))
from mamma_pipeline import CAMS  # noqa: E402 -- needs sys.path set up first
RESOURCES_DIR = MAMMA_ROOT.parent.parent / "resources"
ALL_SESSIONS_DIR = RESOURCES_DIR / "all_sessions"
SESSIONS_DIR = RESOURCES_DIR / "sessions"
MAMMA_RESULTS_DIR = RESOURCES_DIR / "mamma_results"

DEFAULT_POLL_INTERVAL = 15.0

# Activity folders to stage per session, in addition to session_data.txt.
# Mirrors mamma_pipeline.py's own `activities = ['lego']` override (it's
# defined with the full ['animals', 'gaze', 'ghost', 'lego', 'talk'] list
# right above, then immediately narrowed to just 'lego') -- no point staging
# gigabytes of video for activities the pipeline isn't even looking at right
# now. Add to this list (and mamma_pipeline.py's) when more are needed.
ACTIVITIES_TO_STAGE = ["lego_task"]

_WANTED_ACTIVITY_NAMES = {f"{cam}.mp4" for cam in CAMS} | {"videos"}


def _activity_copy_filter(dir_path, names):
    """shutil.copytree `ignore` callback for an activity folder: keep only
    <CAM>.mp4 for the cameras find_videos()/CAMS actually reads, plus a
    'videos' subdirectory (the alternate nested layout it also supports).
    Skips everything else -- audio (.m4a), extra/unused cameras (e.g. E1/E2),
    or any other files -- so staging doesn't copy footage nobody reads.
    Applied at every directory level copytree recurses into, including
    inside 'videos/' itself."""
    return [n for n in names if n not in _WANTED_ACTIVITY_NAMES]


def free_gpu_indices(whitelist: set[int] | None = None) -> list[int]:
    """GPU indices with zero processes right now (any user), via nvidia-smi."""
    try:
        gpus_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
        apps_out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"nvidia-smi query failed: {e}") from e

    busy_uuids = {line.strip() for line in apps_out.strip().splitlines() if line.strip()}
    free = []
    for line in gpus_out.strip().splitlines():
        idx_s, uuid = (p.strip() for p in line.split(",", 1))
        idx = int(idx_s)
        if whitelist is not None and idx not in whitelist:
            continue
        if uuid not in busy_uuids:
            free.append(idx)
    return sorted(free)


def already_processed(sid: str) -> bool:
    d = MAMMA_RESULTS_DIR / sid
    return d.is_dir() and any(d.iterdir())


def discover_candidates(known: set[str]) -> list[str]:
    if not ALL_SESSIONS_DIR.is_dir():
        return []
    ids = sorted(p.name for p in ALL_SESSIONS_DIR.iterdir() if p.is_dir())
    return [sid for sid in ids if sid not in known and not already_processed(sid)]


class Runner:
    def __init__(self, log_dir: Path, mamma_args: list[str], dry_run: bool):
        self.log_dir = log_dir
        self.mamma_args = mamma_args
        self.dry_run = dry_run

        self.lock = threading.Lock()
        self.active_gpus: set[int] = set()
        self.threads: list[threading.Thread] = []
        self.summary: list[tuple[str, int]] = []

    def _log_path(self, sid: str) -> Path:
        return self.log_dir / f"{sid}.log"

    @staticmethod
    def _copy_file_atomic(src: Path, dest: Path) -> None:
        """Copy to a sibling .tmp path then os.replace into dest, so dest only
        ever exists fully-formed or not at all -- an interrupted copy (crash,
        kill, disk pressure) never leaves a partial file at dest that a later
        `dest.is_file()` staged-check would mistake for complete."""
        tmp = dest.with_name(dest.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)

    @staticmethod
    def _copytree_atomic(src: Path, dest: Path, ignore=None) -> None:
        """Same all-or-nothing guarantee as _copy_file_atomic, for a directory tree."""
        tmp = dest.with_name(dest.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp, symlinks=True, ignore=ignore)
        os.replace(tmp, dest)

    def _stage(self, sid: str, log_fh) -> bool:
        """Copy session_data.txt + each of ACTIVITIES_TO_STAGE from all_sessions
        into sessions/<sid>. Per-item idempotent: an item already present at the
        destination is left alone, so a retry after a partial/failed stage only
        copies what's still missing instead of starting over. Each item is
        copied atomically (see _copy_file_atomic/_copytree_atomic) so a partial
        copy from an earlier interrupted run is never mistaken for a complete
        one -- it lands in a .tmp path, not the checked destination."""
        src = ALL_SESSIONS_DIR / sid
        if not src.is_dir():
            print(f"[{sid}] ERROR: not found under {ALL_SESSIONS_DIR}", file=log_fh)
            return False

        dest = SESSIONS_DIR / sid
        if not self.dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        ok = True

        sd_src, sd_dest = src / "session_data.txt", dest / "session_data.txt"
        if sd_dest.is_file():
            print(f"[{sid}] session_data.txt already staged", file=log_fh)
        elif not sd_src.is_file():
            print(f"[{sid}] ERROR: session_data.txt missing under {src}", file=log_fh)
            ok = False
        else:
            print(f"[{sid}] copying session_data.txt", file=log_fh)
            if not self.dry_run:
                try:
                    self._copy_file_atomic(sd_src, sd_dest)
                except Exception as e:
                    print(f"[{sid}] ERROR copying session_data.txt: {e}", file=log_fh)
                    ok = False

        for activity in ACTIVITIES_TO_STAGE:
            act_src, act_dest = src / activity, dest / activity
            if act_dest.is_dir():
                print(f"[{sid}/{activity}] already staged", file=log_fh)
            elif not act_src.is_dir():
                print(f"[{sid}/{activity}] no {activity} folder under {src} — skipping",
                      file=log_fh)
            else:
                print(f"[{sid}/{activity}] copying {act_src} -> {act_dest}", file=log_fh)
                if not self.dry_run:
                    try:
                        self._copytree_atomic(act_src, act_dest, ignore=_activity_copy_filter)
                    except Exception as e:
                        print(f"[{sid}/{activity}] ERROR copying: {e}", file=log_fh)
                        ok = False
        return ok

    def _run_pipeline(self, sid: str, gpu: int, log_fh) -> int:
        # Uses the same interpreter this orchestrator is running under (sys.executable),
        # so it must itself already be launched from the right conda env's python --
        # no env activation/wrapping happens here.
        cmd = [sys.executable, "mamma_pipeline.py", "--sessions", sid, *self.mamma_args]
        print(f"[{sid}] running: {' '.join(cmd)} (CUDA_VISIBLE_DEVICES={gpu})", file=log_fh)
        if self.dry_run:
            print(f"[{sid}] DRY-RUN: skipping actual run", file=log_fh)
            return 0
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log_fh.flush()
        proc = subprocess.run(cmd, cwd=str(MAMMA_ROOT), env=env,
                              stdout=log_fh, stderr=subprocess.STDOUT)
        return proc.returncode

    def _worker(self, sid: str, gpu: int) -> None:
        print(f"[{sid}] starting on GPU {gpu} (log: {self._log_path(sid)})")
        try:
            with open(self._log_path(sid), "w") as log_fh:
                if self._stage(sid, log_fh):
                    rc = self._run_pipeline(sid, gpu, log_fh)
                else:
                    rc = 1

            with self.lock:
                self.summary.append((sid, rc))

            if rc == 0:
                if self.dry_run:
                    print(f"[{sid}] done (GPU {gpu}) — DRY-RUN, not removing {SESSIONS_DIR / sid}")
                else:
                    try:
                        shutil.rmtree(SESSIONS_DIR / sid)
                        print(f"[{sid}] done (GPU {gpu}) — removed from {SESSIONS_DIR}")
                    except Exception as e:
                        print(f"[{sid}] done (GPU {gpu}) but failed to remove "
                              f"{SESSIONS_DIR / sid}: {e}", file=sys.stderr)
            else:
                print(f"[{sid}] FAILED rc={rc} (GPU {gpu}) — see {self._log_path(sid)}; "
                      f"left staged in {SESSIONS_DIR} for retry", file=sys.stderr)
        finally:
            with self.lock:
                self.active_gpus.discard(gpu)

    def launch(self, sid: str, gpu: int) -> None:
        with self.lock:
            self.active_gpus.add(gpu)
        t = threading.Thread(target=self._worker, args=(sid, gpu), daemon=True)
        t.start()
        self.threads.append(t)

    def active_snapshot(self) -> set[int]:
        with self.lock:
            return set(self.active_gpus)

    def join_all(self) -> None:
        for t in self.threads:
            t.join()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run mamma_pipeline.py across sessions, one per idle GPU.")
    ap.add_argument("sessions", nargs="*",
                    help="explicit session ids to run (default: auto-discover from "
                         "resources/all_sessions, re-scanning forever)")
    ap.add_argument("--gpus", default=os.environ.get("GPUS"),
                    help="comma-separated GPU index whitelist (default: all GPUs "
                         "reported by nvidia-smi). Still only used when actually idle.")
    ap.add_argument("--mamma-args", nargs=argparse.REMAINDER, default=[],
                    help="remaining args forwarded to mamma_pipeline.py, e.g. --force. "
                         "Must be LAST on the command line -- it swallows everything "
                         "after it, including session ids.")
    ap.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL,
                    help=f"seconds between nvidia-smi/candidate re-checks (default: "
                         f"{DEFAULT_POLL_INTERVAL})")
    ap.add_argument("--dry-run", action="store_true",
                    help="log planned copy/run/remove actions without doing them")
    args = ap.parse_args()

    whitelist = None
    if args.gpus:
        whitelist = {int(g) for g in args.gpus.replace(",", " ").split()}

    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = MAMMA_ROOT / "run_logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"logs: {log_dir}/<session_id>.log")

    explicit = bool(args.sessions)
    known: set[str] = set()
    candidates: deque[str] = deque()
    if explicit:
        candidates.extend(args.sessions)
        known.update(args.sessions)
    else:
        new = discover_candidates(known)
        candidates.extend(new)
        known.update(new)
        print(f"auto-discovery mode: watching {ALL_SESSIONS_DIR} forever "
              f"(Ctrl-C to stop)")

    runner = Runner(log_dir, args.mamma_args, args.dry_run)

    try:
        while candidates or runner.active_snapshot() or not explicit:
            if not explicit:
                new = discover_candidates(known)
                if new:
                    print(f"discovered {len(new)} new session(s): {', '.join(new)}")
                    candidates.extend(new)
                    known.update(new)

            active = runner.active_snapshot()
            usable = [g for g in free_gpu_indices(whitelist) if g not in active]
            for gpu in usable:
                if not candidates:
                    break
                runner.launch(candidates.popleft(), gpu)

            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        print("\ninterrupted — waiting for active sessions to finish "
              "(Ctrl-C again to force)...", file=sys.stderr)

    try:
        runner.join_all()
    except KeyboardInterrupt:
        print("\nforced exit — active sessions were left running in the "
              "background and their staged data was not cleaned up.",
              file=sys.stderr)
        return 130

    summary = runner.summary
    summary_path = log_dir / "summary.tsv"
    with open(summary_path, "w") as f:
        for sid, rc in summary:
            f.write(f"{sid}\t{rc}\n")

    total = len(summary)
    ok = sum(1 for _, rc in summary if rc == 0)
    print(f"\ndone: {ok}/{total} sessions ok")
    if ok < total:
        print("failed sessions:")
        for sid, rc in summary:
            if rc != 0:
                print(f"  {sid} (rc={rc})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
