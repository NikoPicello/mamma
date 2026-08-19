#!/usr/bin/env bash
# Run mamma_pipeline.py for many sessions in parallel, one GPU per session
# at a time, by launching one `mamma_pipeline.py --sessions <sid>` process
# per session with CUDA_VISIBLE_DEVICES pinned to a single GPU. Each process
# only ever sees one GPU (as cuda:0), so no code inside the pipeline needs
# to know about device placement.
#
# Candidate sessions live in resources/all_sessions/<sid> (a big,
# separately-mounted pool). A session is only copied into resources/sessions/
# <sid> — the local scratch dir mamma_pipeline.py actually reads from — once
# it has a free GPU to run on, so at most one session per GPU slot sits
# staged locally at a time, not the whole candidate list. It's moved to
# resources/processed/<sid> once that session's pipeline run exits 0. A
# failed run's data (copy or pipeline) is left in resources/sessions/<sid>
# (not moved) so a re-run picks it up without re-copying. Sessions already
# present under resources/processed are treated as done and skipped.
#
# Usage:
#   ./run_parallel_sessions.sh                   # all un-processed sessions, autodetected GPUs
#   ./run_parallel_sessions.sh 000000 004096      # only these sessions
#   GPUS="0,1,2,3" ./run_parallel_sessions.sh     # pin to specific GPUs
#   MAMMA_ARGS="--force" ./run_parallel_sessions.sh
#
# Env vars:
#   GPUS         comma/space-separated GPU ids (default: all from nvidia-smi)
#   MAMMA_ENV    micromamba env name (default: mamma)
#   MAMMA_ARGS   extra args forwarded to mamma_pipeline.py, e.g. "--force"
#
# Logs: ./run_logs/<run_id>/<session_id>.log (one per session), plus a
# summary.tsv of "<session_id>\t<exit_code>" lines.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# --- resource dirs ----------------------------------------------------------
# Same layout mamma_pipeline.py resolves (resources/ is a sibling of scripts/).
RESOURCES_DIR="../../resources"
ALL_SESSIONS_DIR="$RESOURCES_DIR/all_sessions"
SESSIONS_DIR="$RESOURCES_DIR/sessions"
PROCESSED_DIR="$RESOURCES_DIR/processed"
mkdir -p "$SESSIONS_DIR" "$PROCESSED_DIR"

MAMMA_ENV="${MAMMA_ENV:-mamma}"
if command -v micromamba >/dev/null 2>&1; then
  PY_CMD=(micromamba run -n "$MAMMA_ENV" python mamma_pipeline.py)
else
  echo "warning: micromamba not found on PATH; falling back to 'python' as-is" >&2
  PY_CMD=(python mamma_pipeline.py)
fi

# --- GPU list -----------------------------------------------------------
if [ -n "${GPUS:-}" ]; then
  # shellcheck disable=SC2206 # word-splitting on comma/space is intentional
  GPU_LIST=(${GPUS//,/ })
else
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
  if [ "${#GPU_LIST[@]}" -eq 0 ]; then
    echo "warning: nvidia-smi found no GPUs (or isn't available); defaulting to GPU 0" >&2
    GPU_LIST=(0)
  fi
fi
echo "GPU slots: ${GPU_LIST[*]}"

# --- candidate session list -------------------------------------------------
if [ "$#" -gt 0 ]; then
  CANDIDATES=("$@")
else
  mapfile -t CANDIDATES < <(find "$ALL_SESSIONS_DIR" -mindepth 1 -maxdepth 1 -type d \
    -printf '%f\n' 2>/dev/null | sort)
fi
if [ "${#CANDIDATES[@]}" -eq 0 ]; then
  echo "no candidate sessions found under $ALL_SESSIONS_DIR" >&2
  exit 1
fi

# Drop anything already archived under resources/processed.
SESSIONS=()
for sid in "${CANDIDATES[@]}"; do
  if [ -d "$PROCESSED_DIR/$sid" ]; then
    echo "[$sid] already in $PROCESSED_DIR — skipping"
  else
    SESSIONS+=("$sid")
  fi
done
if [ "${#SESSIONS[@]}" -eq 0 ]; then
  echo "no sessions to run (all candidates already processed)" >&2
  exit 1
fi
echo "sessions (${#SESSIONS[@]}): ${SESSIONS[*]}"

# --- logging ---------------------------------------------------------------
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="run_logs/${RUN_ID}"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/summary.tsv"
: > "$SUMMARY"
echo "logs: $LOG_DIR/<session_id>.log"

# --- FIFO-backed GPU token pool --------------------------------------------
# One token per GPU; a worker blocks on `read` until a token (GPU id) is
# available, and pushes it back only after its job exits — so a GPU is
# never double-booked even when sessions take wildly different amounts of
# time to finish.
FIFO="$(mktemp -u)"
mkfifo "$FIFO"
exec 3<>"$FIFO"
rm -f "$FIFO"
for gpu in "${GPU_LIST[@]}"; do
  echo "$gpu" >&3
done

# A session is only copied from all_sessions once it actually has a free GPU
# to run on (the `read -u 3 gpu` below blocks until a token is available), so
# at most #GPU_LIST sessions ever sit staged in resources/sessions/ at once —
# not the whole candidate list. Skipped if already staged locally (e.g. left
# behind by a previous failed run) so a retry doesn't re-copy.
for sid in "${SESSIONS[@]}"; do
  read -r -u 3 gpu
  (
    echo "[$sid] starting on GPU $gpu (log: $LOG_DIR/$sid.log)"
    set +e
    if [ -d "$SESSIONS_DIR/$sid" ]; then
      echo "[$sid] already staged in $SESSIONS_DIR — skipping copy" \
        > "$LOG_DIR/$sid.log" 2>&1
      copy_rc=0
    elif [ -d "$ALL_SESSIONS_DIR/$sid" ]; then
      echo "[$sid] copying $ALL_SESSIONS_DIR/$sid -> $SESSIONS_DIR/$sid" \
        > "$LOG_DIR/$sid.log" 2>&1
      cp -a "$ALL_SESSIONS_DIR/$sid" "$SESSIONS_DIR/$sid" >> "$LOG_DIR/$sid.log" 2>&1
      copy_rc=$?
    else
      echo "[$sid] ERROR: not found under $ALL_SESSIONS_DIR or $SESSIONS_DIR" \
        > "$LOG_DIR/$sid.log" 2>&1
      copy_rc=1
    fi

    if [ "$copy_rc" -eq 0 ]; then
      CUDA_VISIBLE_DEVICES="$gpu" "${PY_CMD[@]}" --sessions "$sid" ${MAMMA_ARGS:-} \
        >> "$LOG_DIR/$sid.log" 2>&1
      rc=$?
    else
      rc=$copy_rc
    fi
    # Stay under `set +e` for the rest of this subshell: it must reach the
    # final `echo "$gpu" >&3` no matter what (mv failing, dest existing,
    # anything) — that's what returns the token to the FIFO. A stray failure
    # under `set -e` here would kill the subshell first and leak the token,
    # permanently shrinking the pool and eventually hanging every later
    # `read -u 3 gpu`.
    printf '%s\t%s\n' "$sid" "$rc" >> "$SUMMARY"
    if [ "$rc" -eq 0 ]; then
      if [ -e "$PROCESSED_DIR/$sid" ]; then
        echo "[$sid] done (GPU $gpu) but $PROCESSED_DIR/$sid already exists — leaving staged in $SESSIONS_DIR, not moving" >&2
      elif mv "$SESSIONS_DIR/$sid" "$PROCESSED_DIR/$sid" 2>>"$LOG_DIR/$sid.log"; then
        echo "[$sid] done (GPU $gpu) — moved to $PROCESSED_DIR/$sid"
      else
        echo "[$sid] done (GPU $gpu) but moving $SESSIONS_DIR/$sid -> $PROCESSED_DIR failed — see $LOG_DIR/$sid.log" >&2
      fi
    else
      echo "[$sid] FAILED rc=$rc (GPU $gpu) — see $LOG_DIR/$sid.log; left staged in $SESSIONS_DIR for retry"
    fi
    echo "$gpu" >&3
  ) &
done
wait
exec 3>&-

# --- summary -----------------------------------------------------------
total="${#SESSIONS[@]}"
ok=$(awk -F'\t' '$2==0' "$SUMMARY" | wc -l)
echo
echo "done: ${ok}/${total} sessions ok"
if [ "$ok" -lt "$total" ]; then
  echo "failed sessions:"
  awk -F'\t' '$2!=0 {print "  " $1 " (rc=" $2 ")"}' "$SUMMARY"
  exit 1
fi
