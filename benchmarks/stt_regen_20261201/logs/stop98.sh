#!/bin/bash
cd ~/work/stt_regen/scripts
until [ -f out/mesh/sweep_n64_dt1.250e-14_J0.260.json ]; do sleep 20; done
kill 1087974
echo "stopped 64x64 sweep after J=0.260 (RNG-offset issue found; see README)" >> queue98_mesh.log
