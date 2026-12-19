#!/usr/bin/env bash
set -eu
source ./workers.sh
wave 8 timeline timeline.py
python -u timeline.py test
