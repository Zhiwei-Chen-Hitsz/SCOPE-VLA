#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
if [[ -f .env ]]; then source .env; fi
source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
source "$HOME/piper_collection_v2/camera_tuning_env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /usr/bin/python3 -Bu "$PWD/deploy/client.py" "$@"
