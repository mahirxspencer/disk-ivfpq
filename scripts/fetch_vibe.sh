#!/usr/bin/env bash
# Download one VIBE embedding dataset (https://github.com/vector-index-bench/vibe).
#
#   bash scripts/fetch_vibe.sh
#   bash scripts/fetch_vibe.sh arxiv-nomic-768-normalized
#
# The file lands in $VIBE_DIR (default data/real/vibe) and is resumed with
# -C - when a partial download exists, so an interrupted 1 GB transfer does not
# start over. The HDF5 magic is checked after the transfer: a CDN error page
# saved under the .hdf5 name fails here instead of at the converter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET="${1:-yahoo-minilm-384-normalized}"
DEST="${VIBE_DIR:-data/real/vibe}"
URL="https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/${DATASET}.hdf5"
TARGET="$DEST/${DATASET}.hdf5"

mkdir -p "$DEST"
echo "== fetching $DATASET -> $TARGET =="
# Compare the local size with the final Content-Length first: a complete file
# is a no-op, a partial one resumes with -C -, and curl's 416-on-complete path
# (which depends on the CDN) is never the thing that decides.
EXPECTED=$(curl -sIL --max-time 60 "$URL" |
  awk 'tolower($1) == "content-length:" { value = $2 } END { print value }' | tr -d '\r')
HAVE=$(wc -c < "$TARGET" 2>/dev/null || echo 0)
if [ -f "$TARGET" ] && [ -n "$EXPECTED" ] && [ "$HAVE" = "$EXPECTED" ]; then
  echo "already complete: $HAVE bytes"
else
  curl -L --fail --retry 3 -C - -o "$TARGET" "$URL"
fi

HAVE=$(wc -c < "$TARGET")
if [ -n "$EXPECTED" ] && [ "$HAVE" != "$EXPECTED" ]; then
  echo "FAIL: $TARGET is $HAVE bytes, the server says $EXPECTED"
  exit 1
fi

magic=$(head -c 8 "$TARGET" | od -An -tx1 | tr -d ' \n')
if [ "$magic" != "894844460d0a1a0a" ]; then
  echo "FAIL: $TARGET does not start with the HDF5 magic (got '$magic')"
  exit 1
fi
ls -l "$TARGET"
