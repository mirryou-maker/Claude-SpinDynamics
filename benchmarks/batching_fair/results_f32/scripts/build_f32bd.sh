#!/bin/bash
# Build the f32-batched-demag source tree (shipped from the Windows worktree
# D:/Claude-Code-R/Claude-SD-f32bd, branch feat/f32-batched-demag on c303684 +
# uncommitted changes) in double and float32 on this host.
#   usage: bash build_f32bd.sh <srcdir>      (e.g. ~/work/bfair32/csd)
set -e
SRC=$1
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$(hostname)" = "ubuntu-CYY98" ]; then
  conda activate csdb; export CUDACXX=$CONDA_PREFIX/bin/nvcc CUDAToolkit_ROOT=$CONDA_PREFIX; ARCH=86; J=8
else
  conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc; ARCH=75; J=14
fi
cd "$SRC"
for v in "linux-gcc-cuda:OFF" "linux-gcc-cuda-f32:ON"; do d=${v%%:*}; f=${v##*:}
  cmake -S . -B build/$d -G Ninja -DCMAKE_BUILD_TYPE=Release -DMICROMAG_USE_CUDA=ON -DMICROMAG_FLOAT32=$f \
     -DMICROMAG_CUDA_ARCHS=$ARCH -DCMAKE_DISABLE_FIND_PACKAGE_FFTW3=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
     -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
  cmake --build build/$d -j$J --target _micromag
done
nvcc --version | tail -2
echo BUILD_DONE
