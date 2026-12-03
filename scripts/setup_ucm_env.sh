#!/usr/bin/env bash
# Build the ucm092 environment (vLLM 0.9.2, torch 2.7.0, transformers 4.53.2; pinned to m1's env) at PREFIX.
#   setup_ucm_env.sh <cu126|cu128> <PREFIX> <CONDA> --ucm-tar <uc-manager site-packages tarball>
#   setup_ucm_env.sh <cu126|cu128> <PREFIX> <CONDA> --ucm-sdist <CUDA toolkit root with bin/nvcc>
# cu126 = the m1/m4 build (Ampere/Ada/Hopper). cu128 = Blackwell (sm_120) needs torch/vLLM CUDA 12.8 wheels.
# uc-manager's native stores link CUDA statically: a tarball built on m1 works on any x86_64 glibc>=2.34 host;
# hosts that may only receive code through Git build it from the PyPI sdist instead.
set -euo pipefail
FLAVOR=$1; PREFIX=$2; CONDA=$3; MODE=$4; ARG=$5
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ ! -e $PREFIX ]] || { echo "$PREFIX exists" >&2; exit 1; }
case $FLAVOR in
  cu126) TORCH_INDEX=https://download.pytorch.org/whl/cu126
         VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.9.2/vllm-0.9.2+cu126-cp38-abi3-manylinux1_x86_64.whl ;;
  cu128) TORCH_INDEX=https://download.pytorch.org/whl/cu128
         VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.9.2/vllm-0.9.2-cp38-abi3-manylinux1_x86_64.whl ;;
  *) echo "flavor must be cu126 or cu128" >&2; exit 1 ;;
esac
"$CONDA" create -y -q -p "$PREFIX" python=3.10
PY="$PREFIX/bin/python"; export PIP_DISABLE_PIP_VERSION_CHECK=1
"$PY" -m pip install -q torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 xformers==0.0.30 --index-url "$TORCH_INDEX"
"$PY" -m pip install -q "$VLLM_WHL"
"$PY" -m pip install -q -r "$HERE/env/ucm092.common.txt"
SP=$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
if [[ $MODE == --ucm-tar ]]; then
  tar -xzf "$ARG" -C "$SP"
elif [[ $MODE == --ucm-sdist ]]; then
  B=$(mktemp -d); "$PY" -m pip download -q --no-deps --no-binary :all: uc-manager==0.3.0 -d "$B"
  tar -xzf "$B"/uc_manager-0.3.0.tar.gz -C "$B"
  # The sdist's CMakeLists hard-code CUDA_ROOT=/usr/local/cuda, which may be another CUDA major (CUDA 13 changes
  # the runtime API signatures it uses): build with the toolkit given here.
  { grep -rl --include=CMakeLists.txt '/usr/local/cuda' "$B/uc_manager-0.3.0" || true; } | xargs -r sed -i "s#/usr/local/cuda/\{0,1\}#$ARG/#g"
  # CMake's FindPython takes the newest interpreter on PATH: keep a base conda python out of the build.
  ( cd "$B/uc_manager-0.3.0" && PATH="$ARG/bin:$PREFIX/bin:/usr/local/bin:/usr/bin:/bin" Python_ROOT_DIR="$PREFIX" \
      CUDA_HOME="$ARG" CUDACXX="$ARG/bin/nvcc" PLATFORM=cuda \
      "$PY" -m pip install -q --no-build-isolation --no-deps . )
else
  echo "mode must be --ucm-tar or --ucm-sdist" >&2; exit 1
fi
"$PY" - <<'PY'
import importlib.metadata as m, torch
print({p: m.version(p) for p in ('vllm', 'torch', 'transformers', 'uc-manager', 'triton', 'xformers')})
print('torch cuda', torch.version.cuda, torch.cuda.get_arch_list())
from ucm.store.pcstore import ucmpcstore  # native store
print('ucm native store OK', ucmpcstore.__file__)
PY
"$PY" -m pip freeze | grep -v -E '^uc-manager' > "$PREFIX/freeze.txt"
diff <(grep -v -E '^nvidia-|^(torch|torchaudio|torchvision|xformers|triton|vllm)==' "$PREFIX/freeze.txt" | sort -f) \
     <(sort -f "$HERE/env/ucm092.common.txt") && echo "FREEZE MATCHES m1 (common packages)"
echo SETUP_DONE
