#!/bin/zsh
# Starts the Swift server. Open http://127.0.0.1:8199 in the browser afterwards.
cd "$(dirname "$0")"
Tools/unpack-frontend.sh
exec ./.xcbuild/Build/Products/Release/comfyui-s-server --port 8199 "$@"
