@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output_final.txt"
set "FAILS=0"
echo === ServeLLM final checks %date% %time% === > "%LOG%"
echo.
echo Final checks: PagedAttention kernel, half precision, speculative decoding with 1.7B, demo.
echo Each step shows here; full output goes to check_output_final.txt
echo The first step downloads SmolLM2-1.7B (about 3.4 GB). In total this takes 30 to 45 minutes.
echo Close Llama and leave the window open.
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)

call :step "Download SmolLM2-1.7B (about 3.4 GB)"
python download_model.py smollm2-1.7b >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Kernel tests, including PagedAttention"
python -m pytest tests/test_kernels.py -v >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "All tests"
python -m pytest -q >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Kernel benchmark"
python bench_kernels.py >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine benchmark, GPT-2, float32, with the PagedAttention kernel"
python bench_engine.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine benchmark, GPT-2, float16"
python bench_engine.py --device cuda --dtype float16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine benchmark, SmolLM2-360M, float16"
python bench_engine.py --model weights/smollm2 --device cuda --dtype float16 --quick >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "KV cache and CUDA graphs, float16"
python benchmark.py --device cuda --dtype float16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Batching, float16"
python benchmark_batch.py --device cuda --dtype float16 --batch-sizes 1 4 8 16 32 64 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "ServeLLM vs Hugging Face, float16"
python compare_hf.py --model weights/smollm2 --device cuda --dtype float16 --tokens 128 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Load test, float16, CUDA graphs, up to 64 users"
python load_test.py --spawn weights/gpt2 --device cuda --dtype float16 --cuda-graph --concurrency 1 4 8 16 32 64 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Speculative decoding: SmolLM2-1.7B drafted by 135M, float16"
python benchmark_speculative.py --target weights/smollm2-1.7b --draft weights/smollm2-135m --device cuda --dtype float16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Record the demo"
python demo_record.py --device cuda --dtype float16 --cuda-graph >> "%LOG%" 2>&1 && call :ok || call :bad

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
