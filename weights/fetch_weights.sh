#!/usr/bin/env bash
# Downloads the Ultralytics pretrained checkpoints used by this benchmark,
# verifying each file against the Content-Length advertised by the release
# asset. Safe to re-run: complete files are skipped, partial files resume.
#
# Pass model names to fetch only those, e.g.
#   ./fetch_weights.sh yolo26x yolo11m
#
# --speed-limit/--speed-time abort a transfer that stalls below 1 kB/s for 30 s.
# A plain --retry does not catch that case: a connection that stays open while
# delivering nothing would otherwise hang indefinitely.
set -u

BASE="https://github.com/ultralytics/assets/releases/download/v8.4.0"
MODELS="${*:-yolo26n yolo26s yolo26m yolo26l yolo26x yolo12m yolo11m yolov8m}"

for m in $MODELS; do
  want=$(curl -sIL --max-time 60 "$BASE/$m.pt" \
         | grep -i '^content-length' | tail -1 | tr -d '\r' | awk '{print $2}')

  if [ -z "$want" ]; then
    echo "$m: could not read expected size"
    continue
  fi

  for attempt in $(seq 1 12); do
    have=$(stat -c%s "$m.pt" 2>/dev/null || echo 0)
    [ "$have" = "$want" ] && break

    # A file larger than advertised is corrupt; restart it from scratch.
    if [ "$have" -gt "$want" ] 2>/dev/null; then rm -f "$m.pt"; fi

    echo "$m: attempt $attempt ($have/$want)"

    curl -sL -C - -o "$m.pt" \
         --speed-limit 1024 --speed-time 30 --connect-timeout 20 \
         "$BASE/$m.pt"

    sleep 2
  done

  have=$(stat -c%s "$m.pt" 2>/dev/null || echo 0)

  if [ "$have" = "$want" ]; then
    echo "$m: OK ($have bytes)"
  else
    echo "$m: INCOMPLETE ($have/$want)"
  fi
done
