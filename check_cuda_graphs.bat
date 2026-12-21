@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output_cuda_graphs.txt"
set "FAILS=0"
echo === ServeLLM CUDA graph checks %date% %time% === > "%LOG%"
echo.
echo CUDA graph checks. Each step shows here; full output goes to check_output_cuda_graphs.txt
echo This takes about 5 to 10 minutes. Leave the window open.
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)

call :step "CUDA graph tests"
python -m pytest tests/test_cuda_graph.py -v >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "All other tests (nothing else may break)"
python -m pytest -q >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Generate with SmolLM2 using CUDA graphs"
python generate.py "Explain what a CUDA graph is in two sentences." --model weights/smollm2 --chat --tokens 80 --device cuda --cuda-graph >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "KV cache benchmark, with and without CUDA graphs"
python benchmark.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "ServeLLM vs Hugging Face, with CUDA graphs"
python compare_hf.py --model weights/smollm2 --device cuda --tokens 128 >> "%LOG%" 2>&1 && call :ok || call :bad
call :step "Speculative decoding, with CUDA graphs"
python benchmark_speculative.py --device cuda >> "%LOG%" 2>&1 && call :ok || call :bad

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
