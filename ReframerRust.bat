@echo off
rem Opens the Rust Reframer (reframer-rs). Double-click to start, or drag a .insv / .lrv onto this file.
rem Builds it first if needed. Qt and FFmpeg come from tools\ inside this project.
setlocal
cd /d "%~dp0"
set "PATH=%~dp0tools\qt\6.8.3\msvc2022_64\bin;%~dp0tools\ffmpeg-shared\bin;%USERPROFILE%\.cargo\bin;%PATH%"
set "EXE=%~dp0reframer-rs\target\release\reframer.exe"
if not exist "%EXE%" (
  echo Building Reframer the first time, about a minute...
  pushd reframer-rs && cargo build --release && popd || (pause & exit /b 1)
)
set "FILE=%~1"
if "%FILE%"=="" for %%f in ("media\VID_*.insv") do set "FILE=%%~ff"
start "Reframer" "%EXE%" "%FILE%"
