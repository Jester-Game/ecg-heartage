#!/usr/bin/env bash
# Fetch CODE-15% (Zenodo 4916206) with size AND MD5 verification on every file.
#
# HISTORY, because it explains the design: the first version downloaded parts 0 and 1 cleanly and
# then had 16 consecutive files truncated. Zenodo appears to throttle or drop connections under
# sustained load. curl exited 0 each time because the server closed the connection cleanly, so
# nothing but the hash check caught it. Files arrived at 0.00 to 0.09 GB against an expected 2.67.
#
# So this version:
#   * checks SIZE before MD5. Size is instant and catches truncation immediately, whereas hashing
#     2.7 GB just to learn the file is 50 MB is a waste.
#   * retries each file up to MAX_TRIES with exponential backoff, since the failure is transient.
#   * aborts a stalled transfer via --speed-limit/--speed-time rather than hanging for hours.
#   * pauses between files. We are a guest on someone else's bandwidth, and hammering is both rude
#     and, based on last night, counterproductive.
#
# Safety properties, unchanged:
#   * writes ONLY into data/code15/. Never touches data/ptbxl/.
#   * a file that fails verification is deleted, not kept. A partial file that looks plausible is
#     more dangerous than no file.
#   * already-verified files are skipped, so re-running only fetches what is missing.
#
# Usage:
#   bash scripts/download_code15.sh              # every part not yet verified
#   bash scripts/download_code15.sh 2 3 4        # specific parts
set -uo pipefail

BASE="https://zenodo.org/records/4916206/files"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/code15"
LOG="$DEST/download.log"
MAX_TRIES=6
PAUSE_BETWEEN=45   # seconds, politeness and throttle avoidance
mkdir -p "$DEST"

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
declare -a SIZE_PART=(
  [0]=2672786404  [1]=2668177892  [2]=2680000000  [3]=2680000000
  [4]=2670000000  [5]=2670000000  [6]=2670000000  [7]=2670000000
  [8]=2670000000  [9]=2670000000  [10]=2670000000 [11]=2670000000
  [12]=2670000000 [13]=2670000000 [14]=2670000000 [15]=2700000000
  [16]=2730000000 [17]=780000000
)
MD5_CSV=0107516d3f63864498fb77d15799cc95

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
md5_of() { md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -d' ' -f1; }
size_of() { stat -f%z "$1" 2>/dev/null || stat -c%s "$1"; }

verified() {  # verified <path> <want_md5>
  [ -f "$1" ] && [ "$(md5_of "$1")" = "$2" ]
}

fetch() {  # fetch <name> <want_md5> <min_bytes>
  local name="$1" want="$2" minb="$3" path="$DEST/$1"

  if verified "$path" "$want"; then log "SKIP $name (md5 already ok)"; return 0; fi
  rm -f "$path"   # never resume into an unverified remnant; start clean

  local try=1 backoff=20
  while [ $try -le $MAX_TRIES ]; do
    log "GET  $name (attempt $try/$MAX_TRIES)"
    curl -fL --silent --show-error \
         --connect-timeout 30 \
         --speed-limit 50000 --speed-time 120 \
         -o "$path" "$BASE/$name?download=1" && rc=0 || rc=$?

    if [ -f "$path" ]; then
      local got_size; got_size=$(size_of "$path")
      # Size first: instant, and truncation is the actual failure mode we saw.
      if [ "$got_size" -lt "$minb" ]; then
        log "     truncated: $((got_size/1000000)) MB, expected >= $((minb/1000000)) MB (curl rc=$rc)"
        rm -f "$path"
      elif [ "$(md5_of "$path")" = "$want" ]; then
        log "OK   $name ($((got_size/1000000)) MB, size + md5 verified)"
        return 0
      else
        log "     full size but md5 mismatch, discarding"
        rm -f "$path"
      fi
    else
      log "     no file produced (curl rc=$rc)"
    fi

    try=$((try+1))
    [ $try -le $MAX_TRIES ] && { log "     backing off ${backoff}s"; sleep $backoff; backoff=$((backoff*2)); }
  done
  log "FAIL $name after $MAX_TRIES attempts"
  return 1
}

PARTS=("$@")
if [ ${#PARTS[@]} -eq 0 ]; then
  PARTS=()
  for p in $(seq 0 17); do
    verified "$DEST/exams_part${p}.zip" "${MD5_PART[$p]}" || PARTS+=("$p")
  done
fi

log "=== CODE-15% download v2 starting. parts needed: ${PARTS[*]:-none} ==="
log "free: $(df -h "$DEST" | tail -1 | awk '{print $4}')"

verified "$DEST/exams.csv" "$MD5_CSV" || fetch "exams.csv" "$MD5_CSV" 30000000

ok=(); bad=()
for p in "${PARTS[@]}"; do
  if fetch "exams_part${p}.zip" "${MD5_PART[$p]}" "$(( ${SIZE_PART[$p]} * 95 / 100 ))"; then
    ok+=("$p")
  else
    bad+=("$p")
  fi
  sleep $PAUSE_BETWEEN
done

log "=== verified this run: ${ok[*]:-none} ==="
[ ${#bad[@]} -gt 0 ] && log "=== still missing: ${bad[*]} (re-run to retry only these) ===" && exit 1
log "=== ALL REQUESTED PARTS VERIFIED ==="
