@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output.txt"
set "FAILS=0"
echo === ServeLLM checks %date% %time% === > "%LOG%"
echo.
echo ServeLLM checks on the CPU. Each step shows here; full output goes to check_output.txt
echo The first run downloads about 1 GB of models. Leave the window open.
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
echo activate script: %ACT% >> "%LOG%"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)
where python >> "%LOG%" 2>&1

call :step "Install requirements"
python -m pip install -q -r requirements.txt >> "%LOG%" 2>&1 && call :ok || call :bad
python -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())" >> "%LOG%" 2>&1
call :step "Download models"
(python download_model.py gpt2 && python download_model.py smollm2 && python download_model.py smollm2-135m) >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Tests"
python -m pytest -v >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Generate with GPT-2"
python generate.py "The capital of India is" --tokens 20 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Generate with SmolLM2 chat"
python generate.py "What is the capital of India? Answer in one sentence." --model weights/smollm2 --chat --tokens 40 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "KV cache"
python benchmark.py --prompt-lens 16 256 --new-tokens 64 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Batching"
python benchmark_batch.py --batch-sizes 1 4 8 16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine: continuous batching, prefix caching"
python bench_engine.py --quick >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Quantization"
python eval_perplexity.py --model weights/gpt2 --max-tokens 8000 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Speculative decoding"
python benchmark_speculative.py --tokens 48 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "ServeLLM vs Hugging Face"
python compare_hf.py --model weights/smollm2 --tokens 64 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Load test: many users at once"
python load_test.py --spawn weights/gpt2 --concurrency 1 4 8 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Triton kernels (GPU only, skipped otherwise)"
python bench_kernels.py >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Structured JSON: one example"
python generate.py "Priya is a 24-year-old data analyst from Pune who knows SQL and Python." --model weights/smollm2 --chat --json-schema examples/person.json --tokens 120 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Structured JSON benchmark (slow on a CPU)"
python bench_structured.py --model weights/smollm2 --n 10 >> "%LOG%" 2>&1 && call :ok || call :bad

echo === DONE, %FAILS% failed === >> "%LOG%"
echo.
echo Finished with %FAILS% failed step(s). Tell Claude "done".
pause
exit /b

:step
echo [%time:~0,8%] %~1...
echo. >> "%LOG%"
echo === %~1 === >> "%LOG%"
exit /b 0

:ok
echo            ok
exit /b 0

:bad
echo            FAILED. Claude will read the log.
set /a FAILS+=1
exit /b 0
