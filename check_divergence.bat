@echo off
cd /d "%~dp0"
set "LOG=%~dp0check_output_divergence.txt"
echo.
echo One quick check (about 2 minutes): why the CUDA-graph rows for SmolLM2-1.7B say "NO".
echo Output goes to check_output_divergence.txt
echo.

set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)

python check_divergence.py > "%LOG%" 2>&1 && (echo === DONE, 0 failed === >> "%LOG%") || (echo === FAILED === >> "%LOG%")
type "%LOG%"
echo.
echo Done. Tell Claude "done".
pause
