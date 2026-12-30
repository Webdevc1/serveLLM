"""Downloads a supported model.

  python download_model.py gpt2            GPT-2 small, 124M (Weeks 1-2)
  python download_model.py smollm2         SmolLM2-360M-Instruct, Llama-style chat model (Week 3+)
  python download_model.py smollm2-135m    SmolLM2-135M-Instruct, the draft model for speculative decoding
  python download_model.py smollm2-1.7b    SmolLM2-1.7B-Instruct, a bigger target (about 3.4 GB)
  python download_model.py qwen3-1.7b      Qwen3-1.7B, the one to give tools to (about 4 GB, Apache 2.0)
"""
import sys

from huggingface_hub import hf_hub_download

CHAT_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "generation_config.json"]
QWEN_FILES = ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
              "tokenizer.json", "tokenizer_config.json", "generation_config.json"]
MODELS = {
    "gpt2": ("openai-community/gpt2", ["config.json", "model.safetensors"]),
    "smollm2": ("HuggingFaceTB/SmolLM2-360M-Instruct", CHAT_FILES),
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M-Instruct", CHAT_FILES),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", CHAT_FILES),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", QWEN_FILES),
}

name = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
if name not in MODELS:
    sys.exit(f"Unknown model {name!r}. Choose from: {', '.join(MODELS)}")
repo, files = MODELS[name]
for filename in files:
    print("saved", hf_hub_download(repo, filename, local_dir=f"weights/{name}"))
