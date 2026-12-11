"""Downloads GPT-2 small (124M) into weights/gpt2. Run once."""
from huggingface_hub import hf_hub_download

for filename in ("config.json", "model.safetensors"):
    path = hf_hub_download("openai-community/gpt2", filename, local_dir="weights/gpt2")
    print("saved", path)
