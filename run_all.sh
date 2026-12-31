#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${BIN:-$ROOT/build/yolo_rk_cpp}"
[ -x "$BIN" ] || BIN="$ROOT/yolo_rk_cpp"
[ -x "$BIN" ] || BIN="$ROOT/bin/yolo_rk_cpp"
if [ ! -x "$BIN" ]; then
  echo "error: yolo_rk_cpp not found; run make first or set BIN=/path/to/yolo_rk_cpp" >&2
  exit 1
fi
MODELS="${MODELS:-$ROOT/models}"
LABELS="${LABELS:-$ROOT/config/coco_labels.txt}"
OUT="${OUT:-$ROOT/output}"

if [ "$#" -eq 0 ]; then
  set -- "$ROOT/images"
fi

for name in yolov8n-pose yolo11n-pose yolo26n-pose yolov8n-seg yolo11n-seg yolo26n-seg; do
  task=pose
  case "$name" in
    *-seg) task=seg ;;
  esac
  echo "=== $name ($task) ==="
  "$BIN" --model "$MODELS/$name.rknn" --task "$task" \
    --labels "$LABELS" --out "$OUT" "$@"
done
