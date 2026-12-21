@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output_gpu.txt"
set "FAILS=0"
echo === ServeLLM GPU checks %date% %time% === > "%LOG%"
echo.
echo ServeLLM GPU checks. Each step shows here; full output goes to check_output_gpu.txt
echo This takes roughly 10 to 20 minutes. Leave the window open.
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)

call :step "GPU check"
python check_gpu.py >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Tests (all, including the GPU kernels)"
python -m pytest -q >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "KV cache"
python benchmark.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Batching (up to 64 prompts at once)"
python benchmark_batch.py --device cuda --batch-sizes 1 4 8 16 32 64 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine: continuous batching, prefix caching"
python bench_engine.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Quantization"
python eval_perplexity.py --model weights/gpt2 --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Speculative decoding"
python benchmark_speculative.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "ServeLLM vs Hugging Face"
python compare_hf.py --model weights/smollm2 --device cuda --tokens 128 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Load test: many users at once"
python load_test.py --spawn weights/gpt2 --device cuda --concurrency 1 4 8 16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Triton kernels vs PyTorch"
python bench_kernels.py >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Structured JSON output"
python bench_structured.py --model weights/smollm2 --n 30 --device cuda --out benchmarks/structured_cuda.md >> "%LOG%" 2>&1 && call :ok || call :bad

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
