#!/usr/bin/env bash
set -e

# Directory where this script lives
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Downloading MobileNet-SSD model files..."

# Prototxt (network definition)
if [ ! -f MobileNetSSD_deploy.prototxt ]; then
  wget -O MobileNetSSD_deploy.prototxt \
    "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt"
else
  echo "MobileNetSSD_deploy.prototxt already exists, skipping."
fi

# Caffe model (weights) – ~20MB
if [ ! -f MobileNetSSD_deploy.caffemodel ]; then
  wget -O MobileNetSSD_deploy.caffemodel \
    "https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel"
else
  echo "MobileNetSSD_deploy.caffemodel already exists, skipping."
fi

echo "Done."
