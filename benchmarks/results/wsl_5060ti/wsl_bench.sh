cd ~/work/csd_wsl; export PATH=/usr/local/cuda/bin:/usr/bin:/bin:/usr/lib/wsl/lib
/usr/bin/python3 -u benchmarks/linux_crosssolver_bench.py --py /usr/bin/python3 --mumax ~/work/mumax3/mumax3.11.1_linux_cuda12.9/mumax3 \
  --cs-f64 build/linux-gcc-cuda/python --cs-f32 build/linux-gcc-cuda-f32/python \
  --grids "S2:200,50,1,2D S1:128,128,4,3D X3:256,256,4,3D S3:300,300,6,3D" --json wsl.json
