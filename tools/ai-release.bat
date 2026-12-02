@echo off
setlocal
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "ADMIN_DIR=%ROOT%\agent\logs"
set "REQUEST=%ADMIN_DIR%\ai-mode.request"
set "STATUS=%ADMIN_DIR%\ai-mode.status"

if not exist "%ADMIN_DIR%" (
  echo [ERROR] %ADMIN_DIR% does not exist. Start the game with tools\run-with-agent.bat first.
  exit /b 1
)

if not exist "%STATUS%" (
  echo [WAIT] Hand-back requested. Waiting for the game...
) else (
  echo [WAIT] Hand-back requested.
)
> "%REQUEST%" echo release
echo Run tools\ai-status.bat to check.
endlocal
