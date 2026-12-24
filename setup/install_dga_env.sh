#!/bin/bash
# Build the `dga` conda env for DexGrasp-Anything inference (tested: L40 / sm_89, driver 580).
# Differences from upstream README (py3.8 / torch1.11 / cu113, which cannot target sm_89):
#   python 3.10, torch 2.4.1+cu121, nvcc 12.1 from conda-forge, and three source patches below.
# Set TORCH_CUDA_ARCH_LIST for your GPU (8.9 = L40/4090, 8.6 = A6000/3090, 8.0 = A100).
set -ex
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DGA="$REPO/third_party/DexGrasp-Anything"
ENV_NAME=${ENV_NAME:-dga}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
eval "$(conda shell.bash hook)"
# conda-forge only (avoids the anaconda default-channel ToS prompt)
conda create -y -n $ENV_NAME --override-channels -c conda-forge python=3.10
conda activate $ENV_NAME
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
conda install -y --override-channels -c conda-forge cuda-nvcc=12.1 cuda-cudart-dev=12.1 cuda-libraries-dev=12.1 cuda-version=12.1 gxx_linux-64=11 ninja
export CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1
pip install "numpy<2" "setuptools<81" einops hydra-core==1.2.0 omegaconf==2.2.2 loguru natsort networkx plotly \
  pyquaternion tqdm transforms3d transformations "trimesh<4" plyfile termcolor urdf-parser-py==0.0.4 matplotlib \
  scipy rtree lxml transformers==4.46.1 smplx==0.1.28 tensorboard tabulate "opencv-python-headless<4.11"
mkdir -p "$DGA/src" && cd "$DGA/src"
[ -d pytorch_kinematics ] || git clone https://github.com/Silverster98/pytorch_kinematics
pip install -e pytorch_kinematics
[ -d pointops ] || git clone https://github.com/Silverster98/pointops
pip install --no-build-isolation ./pointops
[ -d Pointnet2.ScanNet ] || git clone https://github.com/daveredrum/Pointnet2.ScanNet.git
# patch 1: setup.py hardcodes compute_37, unsupported by CUDA 12
sed -i 's/os.environ\["TORCH_CUDA_ARCH_LIST"\] = .*/os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")/' Pointnet2.ScanNet/pointnet2/setup.py
pip install --no-build-isolation ./Pointnet2.ScanNet/pointnet2
[ -d CSDF ] || git clone https://github.com/wrc042/CSDF.git
# patch 2: CHECK_EQ(...) << msg was removed from newer torch
sed -i 's/CHECK_EQ(error, cudaSuccess) << " " << cudaGetErrorString(error);/TORCH_CHECK((error) == (cudaSuccess), " ", cudaGetErrorString(error));/' CSDF/csdf/csrc/utils.h
pip install --no-build-isolation -e ./CSDF
[ -d pytorch3d ] || git clone https://github.com/facebookresearch/pytorch3d.git
(cd pytorch3d && MAX_JOBS=${MAX_JOBS:-16} pip install --no-build-isolation .)
pip install "numpy<2"   # some deps pull numpy 2, old trimesh breaks
cd /tmp && python -c "import torch, csdf, pointops_cuda, pointnet2._ext, pytorch3d, pytorch_kinematics; from pytorch3d.ops import knn_points; print('DGA env OK', torch.cuda.is_available())"
