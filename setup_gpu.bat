@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "LOG=%~dp0gpu_setup_output.txt"
set "PIPLOG=%~dp0gpu_setup_pip_log.txt"
echo === ServeLLM GPU setup %date% %time% === > "%LOG%"
echo.
echo ServeLLM GPU setup. Progress shows here; details go to gpu_setup_output.txt
echo.

rem ---- activate the servellm conda environment (same search as run_checks.bat)
set "ACT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
if defined ACT (call "%ACT%" servellm) else (call conda activate servellm)
where python >> "%LOG%" 2>&1
python -m pip show torch >> "%LOG%" 2>&1

rem ---- 1. read the GPU, driver and compute capability
call :say "[1/4] Reading your GPU..."
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  call :say "nvidia-smi was not found. Install or update the NVIDIA driver, then run this again."
  goto :end
)
nvidia-smi >> "%LOG%" 2>&1
set "GPU="
set "DRV="
set "GPU_CC="
for /f "tokens=1-3 delims=," %%a in ('nvidia-smi --query-gpu^=name^,driver_version^,compute_cap --format^=csv^,noheader 2^>nul') do if not defined GPU (
  set "GPU=%%a"
  set "DRV=%%b"
  set "GPU_CC=%%c"
)
if not defined GPU_CC (
  call :say "Could not read the GPU details. Your NVIDIA driver is probably very old: update it, then run this again."
  goto :end
)
set "DRV=!DRV: =!"
set "GPU_CC=!GPU_CC: =!"
for /f "tokens=1 delims=." %%m in ("!DRV!") do set "DRVMAJ=%%m"
for /f "tokens=1,2 delims=." %%x in ("!GPU_CC!") do (
  set "CCMAJ=%%x"
  set "CCMIN=%%y"
)
set /a CCNUM=CCMAJ*10+CCMIN
set /a DRVMAJ=DRVMAJ
call :say "      GPU: !GPU!, driver !DRV!, compute capability !GPU_CC!"

rem ---- 2. pick the PyTorch build
rem PyTorch 2.15 ships CUDA 13.2 builds for RTX 20 / GTX 16 and newer (compute 7.5+), driver 580+.
rem Older GPUs or older drivers get PyTorch 2.14 with CUDA 12.6 (driver 528+).
set "USE_TRITON=no"
if !CCNUM! LSS 50 (
  call :say "This GPU is too old for current PyTorch CUDA builds. Keep using the CPU."
  goto :end
)
if !CCNUM! GEQ 75 if !DRVMAJ! GEQ 580 (
  set "TORCH=torch==2.15.0+cu132"
  set "INDEX=https://download.pytorch.org/whl/cu132"
  set "USE_TRITON=yes"
  goto :install
)
if !DRVMAJ! LSS 528 (
  call :say "Your NVIDIA driver !DRV! is too old for any current PyTorch. Update it from nvidia.com or the NVIDIA App, then run this again."
  goto :end
)
set "TORCH=torch==2.14.1+cu126"
set "INDEX=https://download.pytorch.org/whl/cu126"
if !CCNUM! GEQ 75 (
  set "USE_TRITON=yes"
  call :say "      Note: with an NVIDIA driver of 580 or newer you could use PyTorch 2.15. Using 2.14 for now."
) else (
  call :say "      Note: this GPU is older than RTX 20 / GTX 16, so PyTorch 2.14 is the newest that supports it and the Triton kernels cannot run."
)

:install
call :say "[2/4] Installing !TORCH!. It is a download of a few GB, so this takes a few minutes..."
python -m pip install "!TORCH!" --index-url !INDEX! --log "%PIPLOG%"
if errorlevel 1 (
  call :say "The PyTorch install failed. Tell Claude, who will read gpu_setup_pip_log.txt."
  goto :end
)

call :say "[3/4] Checking that PyTorch can use the GPU..."
python check_gpu.py > "%TEMP%\servellm_gpu_check.txt" 2>&1
set "GPUOK=!errorlevel!"
type "%TEMP%\servellm_gpu_check.txt"
type "%TEMP%\servellm_gpu_check.txt" >> "%LOG%"
if not "!GPUOK!"=="0" (
  call :say "PyTorch still can't use the GPU. Tell Claude."
  goto :end
)

if "!USE_TRITON!"=="yes" (
  call :say "[4/4] Installing Triton for Windows and testing the custom GPU kernels..."
  python -m pip install -U "triton-windows<3.9" --log "%PIPLOG%"
  echo === KERNEL TESTS === >> "%LOG%"
  python -m pytest tests/test_kernels.py -q >> "%LOG%" 2>&1
  if errorlevel 1 (call :say "      Some kernel tests failed. Claude will look at the log.") else (call :say "      Kernel tests passed.")
) else (
  call :say "[4/4] Skipping Triton: it needs an RTX 20 / GTX 16 or newer GPU."
)

:end
echo === END %time% === >> "%LOG%"
echo.
echo Finished. Tell Claude "done". The details are in gpu_setup_output.txt
pause
exit /b

:say
echo %~1
echo %~1 >> "%LOG%"
exit /b 0
