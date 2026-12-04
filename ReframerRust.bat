@echo off
rem Opens the Rust Reframer (reframer-rs). Double-click to start, or drag a .insv / .lrv onto this file.
rem With no file it opens the first recording in media\.
rem Brings the build up to date first (a few seconds when nothing changed, about a minute the first time).
rem Qt and FFmpeg come from tools\ inside this project.
setlocal
cd /d "%~dp0"
set "PATH=%~dp0tools\qt\6.8.3\msvc2022_64\bin;%~dp0tools\ffmpeg-shared\bin;%USERPROFILE%\.cargo\bin;%PATH%"
set "EXE=%~dp0reframer-rs\target\release\reframer.exe"
echo Checking the build...
pushd reframer-rs
cargo build --release -q
if errorlevel 1 (
  popd
  echo.
  echo The build failed; see the messages above.
  pause
  exit /b 1
)
popd
set "FILE=%~1"
if "%FILE%"=="" for %%f in ("media\VID_*.insv") do set "FILE=%%~ff"
start "Reframer" "%EXE%" "%FILE%"
