#!/bin/zsh
# Unpacks the shipped ComfyUI frontend (Vendor/comfyui-frontend) to .xcbuild/frontend, where run.sh and make-app.sh use it.
set -e
cd "$(dirname "$0")/.."
A=(Vendor/comfyui-frontend/comfyui-frontend-*.tar.xz)
D=.xcbuild/frontend
if [ "$(cat $D.version 2>/dev/null)" != "${A[1]:t}" ] || [ ! -f $D/index.html ]; then
  rm -rf $D && mkdir -p $D
  tar xf ${A[1]} -C $D
  echo "${A[1]:t}" > $D.version
fi
python3 -I Tools/patch-image-compare.py "$D"
