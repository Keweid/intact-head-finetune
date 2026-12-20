#!/bin/sh
# Download the official INTACT checkpoints this study started from, verify them, and unpack them
# into $STUDY_DATA/checkpoints/. About 300 MB per archive.
# Usage: sh tools/fetch_official.sh [training seeds, default: 0 42 3072]
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
BASE_URL=${INTACT_BASE_URL:-https://huggingface.co/INTACT-JEPA/INTACT/resolve/main/INTACT}
SUMS=$STUDY_DATA/downloads/SHA256SUMS
[ $# -gt 0 ] || set -- 0 42 3072
mkdir -p "$STUDY_DATA/downloads" && cd "$STUDY_DATA/downloads" || exit 1
for SEED in "$@"; do
  FILE=intact-goal-e1-single-seed$SEED.tar.gz
  WANT=$(grep " $FILE\$" "$SUMS" | cut -d' ' -f1)
  [ -n "$WANT" ] || { echo "no recorded checksum for $FILE"; exit 1; }
  [ -f "$FILE" ] || curl -L --fail -o "$FILE" "$BASE_URL/$FILE" || exit 1
  GOT=$(shasum -a 256 "$FILE" | cut -d' ' -f1)
  [ "$GOT" = "$WANT" ] || { echo "$FILE: checksum mismatch (got $GOT, want $WANT)"; exit 1; }
  # the archive holds checkpoints/<name>/weights_epoch_1.pt; config.json files are already in the repository
  tar -xzf "$FILE" -C "$STUDY_DATA" || exit 1
  echo "$FILE verified and unpacked"
done
