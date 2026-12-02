#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
status=0

python3 "${SCRIPT_DIR}/download_papers.py" || status=1
bash "${SCRIPT_DIR}/clone_repos.sh" || status=1
python3 "${SCRIPT_DIR}/download_dance_videos.py" --situation sBM || status=1
python3 "${SCRIPT_DIR}/download_dance_videos.py" --situation sFM || status=1

exit "${status}"
