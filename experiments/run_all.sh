#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
python demo_filters.py & python demo_global.py & python demo_kidnapped.py & python demo_motion_banana.py & python demo_symmetry.py &
wait
