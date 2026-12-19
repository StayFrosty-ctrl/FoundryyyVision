#!/usr/bin/env bash
set -eu
source ./workers.sh
wave 8 blend blend.py
python -u blend.py test
