@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output_week14.txt"
set "FAILS=0"
echo === ServeLLM Week 14 checks %date% %time% === > "%LOG%"
echo.
echo Week 14 checks: batched paged attention and engine CUDA graphs.
echo Each step shows here; full output goes to check_output_week14.txt
echo This takes about 10 minutes. Close Llama and leave the window open.
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)

call :step "Week 14 tests"
python -m pytest tests/test_engine_graphs.py -v >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "All tests (nothing else may break)"
python -m pytest -q >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine benchmark, GPT-2"
python bench_engine.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Engine benchmark, SmolLM2 (quick)"
python bench_engine.py --model weights/smollm2 --device cuda --quick >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Load test, server without CUDA graphs"
python load_test.py --spawn weights/gpt2 --device cuda --concurrency 1 4 8 16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Load test, server with CUDA graphs"
python load_test.py --spawn weights/gpt2 --device cuda --cuda-graph --concurrency 1 4 8 16 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Batching benchmark again (last time Llama was open)"
python benchmark_batch.py --device cuda --batch-sizes 1 4 8 16 32 64 >> "%LOG%" 2>&1 && call :ok || call :bad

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
