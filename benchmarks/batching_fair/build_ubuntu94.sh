set -e
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
cd ~/work/bfair/csd
for v in "linux-gcc-cuda:OFF" "linux-gcc-cuda-f32:ON"; do d=${v%%:*}; f=${v##*:}
cmake -S . -B build/$d -G Ninja -DCMAKE_BUILD_TYPE=Release -DMICROMAG_USE_CUDA=ON -DMICROMAG_FLOAT32=$f \
   -DMICROMAG_CUDA_ARCHS=75 -DCMAKE_DISABLE_FIND_PACKAGE_FFTW3=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build/$d -j14 --target _micromag
done
nvcc --version | tail -2
echo BUILD_DONE
