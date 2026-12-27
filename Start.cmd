@echo off
cd /d "%~dp0"
if not exist "%~dp0python\pythonw.exe" (
    echo Python runtime missing. Download Loot-Lens.zip from the release Assets.
    echo https://github.com/Mashir0ch/Loot-Lens/releases/latest
    echo Extract the entire archive before running Start.cmd.
    pause
    exit /b 1
)
start "" "%~dp0python\pythonw.exe" -E -s "%~dp0updater.py" --startup
