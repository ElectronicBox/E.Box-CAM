@echo off
setlocal
cd /d "%~dp0"
echo [1/2] Setting up portable environment...

REM Use the bundled python-runtime
set "PYTHON_EXE=%~dp0python-runtime\python.exe"
set "PYTHONHOME=%~dp0python-runtime"
set "PYTHONPATH=%~dp0"
set "PYTHONPYCACHEPREFIX=%~dp0config\pycache"

REM Add FFmpeg, runtime DLLs, torch, and onnxruntime capi (TensorRT/cuDNN) to PATH
set "PATH=%~dp0ffmpeg-bin;%~dp0python-runtime;%~dp0python-runtime\Lib\site-packages\torch\lib;%~dp0python-runtime\Lib\site-packages\onnxruntime\capi;%PATH%"

echo [2/2] E.Box CAM...
echo.
set "PROVIDER=cuda"
for /f "tokens=1" %%P in ('python-runtime\python.exe config\provider_probe.py 2^>nul') do set "PROVIDER=%%P"

if /i "%PROVIDER%"=="tensorrt" (
    set "PROVIDERS=--execution-provider tensorrt cuda"
    echo [provider] TensorRT is available. Using TensorRT + CUDA.
) else if /i "%PROVIDER%"=="cuda" (
    set "PROVIDERS=--execution-provider cuda"
    echo [provider] TensorRT is unavailable. Using CUDA.
) else (
    set "PROVIDERS=--execution-provider cpu"
    echo [provider] No GPU provider is available. Using CPU.
)

echo.
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" modules\run.py %PROVIDERS% %*
) else (
    echo [ERROR] Python runtime not found at: %PYTHON_EXE%
    echo Please ensure the 'python-runtime' folder is present.
)
pause