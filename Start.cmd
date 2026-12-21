@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "web_env\Scripts\python.exe" (
  "web_env\Scripts\python.exe" -B start_web.py %*
  goto done
)
py -3 -V >nul 2>&1
if not errorlevel 1 (
  py -3 -B start_web.py %*
  goto done
)
python -V >nul 2>&1
if not errorlevel 1 (
  python -B start_web.py %*
  goto done
)
echo Python 3.10+ is required. Please use the Python environment from class.
:done
pause
