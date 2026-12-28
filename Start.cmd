@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "python\pythonw.exe" (
    echo Downloading the bundled Python runtime for PoligonLoot...
    powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $base='https://raw.githubusercontent.com/Mashir0ch/Loot-Lens/refs/heads/downloads/v2.32/'; $temp=Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()); New-Item -ItemType Directory -Path $temp | Out-Null; try { $zip=Join-Path $temp 'Loot-Lens.zip'; $sums=(Invoke-WebRequest -UseBasicParsing ($base+'SHA256SUMS.txt')).Content; if ($sums -notmatch '(?m)^([a-f0-9]{64})  Loot-Lens\.zip\r?$') { throw 'Checksum missing' }; $expected=$Matches[1]; Invoke-WebRequest -UseBasicParsing ($base+'Loot-Lens.zip') -OutFile $zip; if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Checksum mismatch' }; Expand-Archive -LiteralPath $zip -DestinationPath $temp; $runtime=Join-Path $temp 'LootLens\python'; if (!(Test-Path -LiteralPath (Join-Path $runtime 'pythonw.exe'))) { throw 'Python runtime missing in archive' }; Copy-Item -LiteralPath $runtime -Destination (Get-Location).Path -Recurse -Force } finally { Remove-Item -LiteralPath $temp -Recurse -Force }"
    if errorlevel 1 goto failed
    if not exist "python\pythonw.exe" goto failed
)
start "" "%~dp0python\pythonw.exe" -E -s "%~dp0updater.py" --startup
exit /b
:failed
echo Could not restore Python. Download Loot-Lens.zip and extract it completely:
echo https://github.com/Mashir0ch/Loot-Lens/releases/latest
pause
exit /b 1
