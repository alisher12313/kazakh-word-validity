#!/usr/bin/env bash
# Optional: run the real hunspell (Debian trixie, hunspell + hunspell-kk) on a word list in Docker.
#   scripts/hunspell_crosscheck.sh DIR    (DIR contains words.txt with "^word" per line)
# Writes DIR/hunspell_pipe.txt and DIR/versions.txt; then run baselines/hunspell_crosscheck.py.
set -euo pipefail
DIR="$(cd "$1" && pwd -W 2>/dev/null || cd "$1" && pwd)"
MSYS_NO_PATHCONV=1 docker run --rm -v "$DIR:/w" debian:trixie-slim bash -c \
  "apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends hunspell hunspell-kk >/dev/null \
   && dpkg-query -W hunspell hunspell-kk libhunspell-1.7-0 > /w/versions.txt \
   && sha256sum /usr/share/hunspell/kk_KZ.aff /usr/share/hunspell/kk_KZ.dic >> /w/versions.txt \
   && hunspell -i utf-8 -d kk_KZ -a < /w/words.txt > /w/hunspell_pipe.txt"
