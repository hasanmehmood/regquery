#!/bin/sh
# Load more CFR titles into a running stack.
#
#   ./scripts/load.sh 21,29        load titles 21 and 29 (adds to what is there)
#   ./scripts/load.sh --all        load every title (hours with vectors)
#
# Extra flags are passed to the loader, e.g. --no-vectors for a fast
# keyword-only index. Title numbers: https://www.ecfr.gov
set -e
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
  echo "usage: $0 <titles, e.g. 21,29> [loader flags] | --all [loader flags]" >&2
  exit 1
fi
if [ "$1" = "--all" ]; then
  shift
  exec docker compose run --rm app python -m app.ingest --all --resume "$@"
fi
titles="$1"; shift
exec docker compose run --rm app python -m app.ingest --titles "$titles" --resume "$@"
