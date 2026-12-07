#!/bin/bash
cd ~/work/stt_regen/scripts
while kill -0 1047980 2>/dev/null; do sleep 20; done
bash queue98_mesh.sh >> queue98_mesh.log 2>&1
