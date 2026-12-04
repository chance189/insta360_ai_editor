@echo off
rem Opens the Reframer app with the project's own Python (tools\reframer\.venv).
rem Double-click: opens media\edit.json. Or drag a day folder / edit.json onto this file.
setlocal
cd /d "%~dp0"
set "PY=%~dp0tools\reframer\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo The reframer environment isn't set up yet. Running setup once...
  python tools\reframer\reframer.py setup || py -3 tools\reframer\reframer.py setup || (pause & exit /b 1)
)

set "PROJ=%~1"
if "%PROJ%"=="" set "PROJ=media\edit.json"
if exist "%PROJ%\" (
  if not exist "%PROJ%\edit.json" "%PY%" tools\reframer\reframer.py init "%PROJ%"
  set "PROJ=%PROJ%\edit.json"
)
if not exist "%PROJ%" (
  echo Can't find %PROJ%. Drag a day folder onto Reframer.bat, or put footage in media\ and run:
  echo   tools\reframer\.venv\Scripts\python.exe tools\reframer\reframer.py init media
  pause
  exit /b 1
)

rem The console stays minimized while the app runs; it pops up with the error if anything fails.
start "Reframer" /min cmd /c ""%PY%" tools\reframer\reframer.py edit "%PROJ%" || pause"
