@echo off
REM 启动 OPA 取证侧车（Python）。平台侧只通过 HTTP 调用它，不直接跑 PyTorch。
setlocal

if "%OPA_WEIGHTS_DIR%"=="" set OPA_WEIGHTS_DIR=E:\sysu-exchange\Projects\OPA\weights
if "%OPA_YUNET%"=="" set OPA_YUNET=%OPA_WEIGHTS_DIR%\face\yunet.onnx
if "%OPA_PORT%"=="" set OPA_PORT=3210

set PY=E:\conda\envs\pytorch\python.exe
if not exist "%PY%" set PY=python

echo [opa] weights : %OPA_WEIGHTS_DIR%
echo [opa] yunet   : %OPA_YUNET%
echo [opa] port    : %OPA_PORT%
"%PY%" "%~dp0opa_service\server.py"
