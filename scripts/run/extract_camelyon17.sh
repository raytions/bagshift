#!/usr/bin/env bash
# Unzip CAMELYON17 training WSIs under ${BAGSHIFT_DATA_ROOT}. I/O only; resumable via .done markers.
# Progress: tail -f "$DST/extract.log"; ls "$DST"/center_*/*.done | wc -l   (107 zips incl. *_part_N = finished; log ends with ALL DONE)
set -euo pipefail
SRC=${SRC:-${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON17/training}
DST=${DST:-${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/training}
mkdir -p "$DST"
cp -n "$SRC/stage_labels.csv" "$SRC/lesion_annotations.zip" "$DST/"
[ -d "$DST/lesion_annotations" ] || unzip -q -o "$SRC/lesion_annotations.zip" -d "$DST/lesion_annotations"
for zip in "$SRC"/center_*/patient_*.zip; do
  center=$(basename "$(dirname "$zip")"); name=$(basename "$zip" .zip)
  out="$DST/$center"; mkdir -p "$out"
  [ -f "$out/$name.done" ] && continue
  echo "$(date '+%F %T') start $center/$name"
  ionice -c3 nice -n 19 unzip -q -o "$zip" -d "$out"
  touch "$out/$name.done"
  echo "$(date '+%F %T') done  $center/$name ($(ls "$DST"/center_*/*.done | wc -l)/100)"
done
echo "$(date '+%F %T') ALL DONE"
