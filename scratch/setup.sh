#!/bin/bash
# One-shot setup on a fresh Colab GPU runtime. Logs go to /content/setup.log and /content/serve.log.
set -ex
unset ${!UV_@}  # Colab points uv at the system Python
nvidia-smi
df -h /content /dev/shm
pip install -q uv
uv venv -q /content/venv --python 3.12
source /content/venv/bin/activate
cd /content/vllm-omni
(uv pip install -q "huggingface_hub>=1" && hf download openbmb/MiniCPM-o-4_5 --local-dir /content/model > /content/model.log 2>&1 && echo MODEL_OK) &
uv pip install -q vllm==0.36.0 --index-strategy unsafe-first-match \
  --extra-index-url https://wheels.vllm.ai/770a0d5eab903ce8c34f7fd24334cb190dabae94/cu132 \
  --extra-index-url https://download.pytorch.org/whl/cu132
VLLM_OMNI_TARGET_DEVICE=cuda SETUPTOOLS_SCM_PRETEND_VERSION=0.36.0.dev0 uv pip install -q -e . step-audio2==1.0.0
python -c "import torch, vllm; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), 'vllm', vllm.__version__)"
wait
echo SETUP_OK
exec python -u scratch/serve.py /content/model > /content/serve.log 2>&1
