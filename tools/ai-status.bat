@echo off
setlocal
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "ADMIN_DIR=%ROOT%\agent\logs"
set "REQUEST=%ADMIN_DIR%\ai-mode.request"
set "STATUS=%ADMIN_DIR%\ai-mode.status"

if exist "%REQUEST%" (
  echo [PENDING] A request is waiting to be applied. Start or resume the game.
)
if not exist "%STATUS%" (
  echo [INFO] No status yet. Start the game with tools\run-with-agent.bat and run tools\ai-takeover.bat.
  endlocal & exit /b 0
)
echo ---
type "%STATUS%"
echo ---
endlocal
