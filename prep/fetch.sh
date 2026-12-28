#!/usr/bin/env bash
# prep/fetch.sh <url> <output path>   Resumable download that keeps trying for up to 12 hours (the local resolver drops out at times).
set -u; url=$1; out=$2; mkdir -p "$(dirname "$out")"; [ -s "$out" ] && { echo "have $out"; exit 0; }
for i in $(seq 1 720); do
  curl -sS --fail -L --retry 5 --retry-all-errors --retry-delay 5 -C - -o "$out.part" "$url" 2>/dev/null && { mv "$out.part" "$out"; echo "ok $out $(du -h "$out" | cut -f1)"; exit 0; }
  sleep 60
done; echo "FAILED $out"; exit 1
