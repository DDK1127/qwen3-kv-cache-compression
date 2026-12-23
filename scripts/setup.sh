set -e
export PATH=$HOME/.local/bin:$PATH
cd ~/kv-hackathon
uv venv --python 3.13.5 .venv
source .venv/bin/activate
uv pip install "torch==2.11.0" "triton==3.6.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install "transformers==4.57.6" "tokenizers==0.22.2" "safetensors==0.8.0" "accelerate==1.16.0" "huggingface_hub==0.36.2" "numpy==2.5.5" datasets
python -c "import torch,transformers,triton,numpy;print(torch.__version__,transformers.__version__,triton.__version__,numpy.__version__,torch.cuda.is_available())"
hf download Qwen/Qwen3-8B
echo SETUP_DONE
