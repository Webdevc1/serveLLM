@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output.txt"
echo === ServeLLM checks %date% %time% === > "%LOG%"
set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
echo activate script: %ACT% >> "%LOG%"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)
where python >> "%LOG%" 2>&1
echo === INSTALL === >> "%LOG%"
python -m pip install -q -r requirements.txt >> "%LOG%" 2>&1
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" >> "%LOG%" 2>&1
echo === DOWNLOADS === >> "%LOG%"
python download_model.py smollm2 >> "%LOG%" 2>&1
python download_model.py smollm2-135m >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo === TESTS === >> "%LOG%"
python -m pytest -v >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo === GENERATE: GPT-2 === >> "%LOG%"
python generate.py "The capital of India is" --tokens 20 >> "%LOG%" 2>&1
echo === GENERATE: SmolLM2 chat === >> "%LOG%"
python generate.py "What is the capital of India? Answer in one sentence." --model weights/smollm2 --chat --tokens 40 >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo === BENCHMARK: KV CACHE === >> "%LOG%"
python benchmark.py --prompt-lens 16 256 --new-tokens 64 >> "%LOG%" 2>&1
echo === BENCHMARK: BATCHING === >> "%LOG%"
python benchmark_batch.py --batch-sizes 1 4 8 16 >> "%LOG%" 2>&1
echo === BENCHMARK: ENGINE === >> "%LOG%"
python bench_engine.py --quick >> "%LOG%" 2>&1
echo === BENCHMARK: QUANTIZATION === >> "%LOG%"
python eval_perplexity.py --model weights/gpt2 --max-tokens 8000 >> "%LOG%" 2>&1
echo === BENCHMARK: SPECULATIVE === >> "%LOG%"
python benchmark_speculative.py --tokens 48 >> "%LOG%" 2>&1
echo === BENCHMARK: VS HUGGING FACE === >> "%LOG%"
python compare_hf.py --model weights/smollm2 --tokens 64 >> "%LOG%" 2>&1
echo === BENCHMARK: LOAD TEST === >> "%LOG%"
python load_test.py --spawn weights/gpt2 --concurrency 1 4 8 >> "%LOG%" 2>&1
echo === BENCHMARK: KERNELS === >> "%LOG%"
python bench_kernels.py >> "%LOG%" 2>&1
echo === DONE === >> "%LOG%"
