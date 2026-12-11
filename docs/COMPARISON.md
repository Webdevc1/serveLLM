# Comparing with vLLM and llama.cpp

Use the same model, the same hardware and the same load. `load_test.py` speaks the OpenAI API,
so it works against all three servers.

## ServeLLM

    python load_test.py --spawn weights/smollm2

## vLLM (needs Linux and an NVIDIA GPU, e.g. a Kaggle notebook)

    pip install vllm
    vllm serve HuggingFaceTB/SmolLM2-360M-Instruct --port 8000
    python load_test.py --url http://localhost:8000 --model-name HuggingFaceTB/SmolLM2-360M-Instruct

## llama.cpp

Build or download llama.cpp, convert the model to GGUF with its `convert_hf_to_gguf.py`, then:

    llama-server -m smollm2-360m.gguf --port 8000
    python load_test.py --url http://localhost:8000

Report all three in one table, and say where ServeLLM loses as well as where it wins.
