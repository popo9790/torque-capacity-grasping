#!/bin/bash
# Clone DexGrasp-Anything, download its DexGraspNet checkpoint and the YCB 035_power_drill mesh.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$REPO/third_party" "$REPO/assets/ycb" "$REPO/ckpts"
if [ ! -d "$REPO/third_party/DexGrasp-Anything" ]; then
  git clone --depth 1 https://github.com/4DVLab/DexGrasp-Anything.git "$REPO/third_party/DexGrasp-Anything"
fi
if [ ! -f "$REPO/ckpts/DexGraspNet.pth" ]; then
  curl -L -o "$REPO/ckpts/DexGraspNet.pth" https://huggingface.co/GaussionZhong/Dexgraspanyting/resolve/main/DexGraspNet.pth
fi
if [ ! -d "$REPO/assets/ycb/035_power_drill" ]; then
  curl -L -o /tmp/drill.tgz http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/035_power_drill_google_16k.tgz
  tar --no-same-owner -xzf /tmp/drill.tgz -C "$REPO/assets/ycb" && rm /tmp/drill.tgz
fi
echo "assets ready"
