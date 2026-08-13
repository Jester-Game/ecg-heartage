#!/usr/bin/env bash
# Fetch a SUBSET of CODE-15% (Zenodo 4916206) with MD5 verification on every file.
#
# Why a subset: the full record is 46.3 GB across 18 parts. Two parts give roughly 38,000 exams,
# which is already ~1.8x the entire PTB-XL dataset, and is plenty to answer whether the
# mortality-predictive signal survives cheap-hardware degradation. Take more later if needed.
#
# Safety properties, because this runs unattended overnight:
#   * writes ONLY into data/code15/. Never touches data/ptbxl/ or anything else.
#   * every file is MD5-checked against the manifest Zenodo published. A mismatch moves the file
#     aside as .corrupt and reports it rather than leaving a bad file that looks fine.
#   * already-verified files are skipped, so re-running is safe and cheap.
#   * curl -C - resumes a partial transfer instead of restarting.
#   * set -euo pipefail, so it stops on the first real error rather than ploughing on.
#
# Usage:
#   bash scripts/download_code15.sh              # exams.csv + parts 0 and 1
#   bash scripts/download_code15.sh 0 1 2 3      # explicit part list
set -euo pipefail

BASE="https://zenodo.org/records/4916206/files"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/code15"
LOG="$DEST/download.log"
mkdir -p "$DEST"

PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(0 1)

# MD5s copied from the Zenodo API manifest on 2026-08-12. If Zenodo ever re-uploads a file these
# go stale, which is exactly what we want: a stale hash fails loudly instead of silently accepting
# different data.
declare -a MD5_PART=(
  [0]=2bed0dc753d16beef8c2f7627e2b6ea4 [1]=b32446cdb93247d07550509a204a061d
  [2]=e2862a75eeb6245b148c6c520245c0e0 [3]=623e073c1e1323cb69a219e5f9bedaf3
  [4]=e5f958b7c31bd82a6bc76fcf6aed5713 [5]=2730cb080d03d61681ded6609c18c9d8
  [6]=4cd7537330f0a62ffcc6cc40c63774eb [7]=aec8d97e8dde9ac15f5c671c168fdfbe
  [8]=96adb16ee032e4e41528c04fd7b582ee [9]=8d74d7032396298304b51e447b73d40f
  [10]=26bf9e387289dabbb140c0453853872b [11]=dd99137b6c199c9558bc2c2b6ae0e4dc
  [12]=c25b38260fb46edff089fa56eb442ddb [13]=5472ba3186e39bd03e888e486143bf7a
  [14]=0a0458779f5e795df20cb07db6e50682 [15]=cf99b9c54cf7c15b9b683511cd5e6d5a
  [16]=64c210e19cf1c0abac3e643f88708ebd [17]=6e9ac2e36197c4d301df91d7dc6877c0
)
MD5_CSV=0107516d3f63864498fb77d15799cc95

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

md5_of() { md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -d' ' -f1; }

fetch() {  # fetch <filename> <expected_md5>
  local name="$1" want="$2" path="$DEST/$1"
  if [ -f "$path" ] && [ "$(md5_of "$path")" = "$want" ]; then
    log "SKIP $name (already present, md5 ok)"; return 0
  fi
  log "GET  $name"
  curl -fL --retry 5 --retry-delay 10 -C - --silent --show-error -o "$path" "$BASE/$name?download=1"
  local got; got="$(md5_of "$path")"
  if [ "$got" != "$want" ]; then
    mv "$path" "$path.corrupt"
    log "FAIL $name md5 mismatch: got $got want $want -> moved to $name.corrupt"
    return 1
  fi
  log "OK   $name ($(du -h "$path" | cut -f1), md5 verified)"
}

log "=== CODE-15% subset download starting, parts: ${PARTS[*]} ==="
log "dest: $DEST"
log "free: $(df -h "$DEST" | tail -1 | awk '{print $4}')"

# Labels first. It is 40 MB and contains age, sex, death and follow-up time for ALL 345,779
# exams, so it lets us plan before committing to gigabytes of waveforms.
fetch "exams.csv" "$MD5_CSV"

failed=()
for p in "${PARTS[@]}"; do
  fetch "exams_part${p}.zip" "${MD5_PART[$p]}" || failed+=("$p")
done

if [ ${#failed[@]} -gt 0 ]; then
  log "=== DONE WITH FAILURES: parts ${failed[*]} did not verify ==="
  exit 1
fi
log "=== ALL FILES VERIFIED ==="
ls -lh "$DEST" | tail -n +2 | awk '{print "  "$9" "$5}' | tee -a "$LOG"
