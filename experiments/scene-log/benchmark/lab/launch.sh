#!/usr/bin/env bash
# Use a fresh private data directory with the required inputs already staged.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=1
for f in campus.mp4 ut.xls contact-windows.json; do test -s "$f"; done
python -c 'import cv2,xlrd,torch;from transformers import VideoMAEModel; print(torch.cuda.device_count(),torch.cuda.get_device_name())'
python -u prepare.py
for name in hmdb ucf; do python repair.py "$name"; done
