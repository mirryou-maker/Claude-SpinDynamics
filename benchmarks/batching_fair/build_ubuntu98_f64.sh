set -e
source ~/miniforge3/etc/profile.d/conda.sh; conda activate csdb
cd ~/work/bfair/csd
export CUDACXX=$CONDA_PREFIX/bin/nvcc CUDAToolkit_ROOT=$CONDA_PREFIX
cmake -S . -B build/linux-gcc-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMICROMAG_USE_CUDA=ON -DMICROMAG_FLOAT32=OFF \
   -DMICROMAG_CUDA_ARCHS=86 -DCMAKE_DISABLE_FIND_PACKAGE_FFTW3=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build/linux-gcc-cuda -j8 --target _micromag
ls build/linux-gcc-cuda/python
nvcc --version | tail -2
echo BUILD_DONE
