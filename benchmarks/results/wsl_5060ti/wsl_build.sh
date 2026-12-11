set -e
cd ~/work/csd_wsl; export PATH=/usr/local/cuda/bin:/usr/bin:/bin:/usr/lib/wsl/lib
PB=$(/usr/bin/python3 -m pybind11 --cmakedir)
for v in f64 f32; do
  B=build/linux-gcc-cuda; X=""
  if [ $v = f32 ]; then B=build/linux-gcc-cuda-f32; X=-DMICROMAG_FLOAT32=ON; fi
  cmake --preset linux-gcc-cuda -B $B -DMICROMAG_CUDA_ARCHS=120 -DMICROMAG_BUILD_TESTS=OFF -DPython_EXECUTABLE=/usr/bin/python3 \
    -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3 -Dpybind11_DIR=$PB $X > cfg_$v.log 2>&1 || { tail -15 cfg_$v.log; exit 1; }
  cmake --build $B -j8 --target _micromag > build_$v.log 2>&1 || { grep -m8 -i error build_$v.log; tail -5 build_$v.log; exit 1; }
  echo "built $v"
done
for d in linux-gcc-cuda linux-gcc-cuda-f32; do PYTHONPATH=build/$d/python /usr/bin/python3 -c "import micromag as m; print(m.__file__, m.cuda_available())"; done
