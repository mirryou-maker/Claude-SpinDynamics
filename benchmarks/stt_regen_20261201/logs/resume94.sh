#!/bin/bash
cd ~/work/stt_regen/scripts
while kill -0 3223158 2>/dev/null; do sleep 20; done
bash queue94.sh >> queue94.log 2>&1
bash queue94b.sh >> queue94b.log 2>&1
