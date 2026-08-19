"""Rename '<task>_task' session subdirectories to '<task>'.

Some sessions under resources/sessions/<sid>/ have their activity folders
suffixed with '_task' (e.g. 'lego_task', 'gaze_task') while others already
use the clean name ('lego', 'gaze'). mamma_pipeline.py's activity discovery
only looks for the clean name (`os.path.join(sid_path, activity)`), so every
session that only has the '_task'-suffixed form is silently skipped ("no
camera videos found, skipping").

This script renames every '<name>_task' directory to '<name>', one session
at a time. If both '<name>' and '<name>_task' already exist in the same
session, that pair is skipped with a warning — deciding which one is
authoritative is a manual call, not this script's to make.

Dry-run by default; pass --apply to actually rename.

    python scripts/rename_task_dirs.py                       # preview
    python scripts/rename_task_dirs.py --apply                # do it
    python scripts/rename_task_dirs.py --sessions-root /path/to/sessions --apply
"""
import argparse
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TASK_SUFFIX = "_task"


def default_sessions_root() -> Path:
    """Mirrors mamma_pipeline.py's own resources/sessions derivation."""
    main_path = _REPO_ROOT.parents[1]
    return main_path / "resources" / "sessions"


def find_renames(sessions_root: Path):
    """Return (renames, collisions) — lists of (session_id, src, dst)."""
    renames, collisions = [], []
    for sid_path in sorted(sessions_root.glob("*")):
        if not sid_path.is_dir():
            continue
        for entry in sorted(sid_path.iterdir()):
            if not entry.is_dir() or not entry.name.endswith(_TASK_SUFFIX):
                continue
            dst = sid_path / entry.name[: -len(_TASK_SUFFIX)]
            (collisions if dst.exists() else renames).append((sid_path.name, entry, dst))
    return renames, collisions


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--sessions-root", default=None,
                        help="Path to resources/sessions (default: derived "
                             "the same way mamma_pipeline.py does)")
    parser.add_argument("--apply", action="store_true",
                        help="Actually perform the renames. Without this "
                             "flag, only prints what would happen.")
    args = parser.parse_args()

    sessions_root = Path(args.sessions_root) if args.sessions_root else default_sessions_root()
    if not sessions_root.is_dir():
        raise SystemExit(
            f"sessions root not found: {sessions_root}\n"
            f"(pass --sessions-root explicitly if the default derivation is wrong here)"
        )

    renames, collisions = find_renames(sessions_root)

    for sid, src, dst in collisions:
        print(f"[{sid}] SKIP: both {src.name!r} and {dst.name!r} exist — resolve manually")

    for sid, src, dst in renames:
        prefix = "" if args.apply else "(dry run) "
        print(f"[{sid}] {prefix}{src.name} -> {dst.name}")
        if args.apply:
            src.rename(dst)

    tail = "" if args.apply else " — pass --apply to actually rename"
    print(f"\n{len(renames)} renamed{tail}, {len(collisions)} skipped (collisions)")


if __name__ == "__main__":
    main()
