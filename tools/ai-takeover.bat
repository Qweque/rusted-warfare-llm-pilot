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

set "DIFF=3"
if not "%~1"=="" set "DIFF=%~1"
if not exist "%STATUS%" (
  echo [WAIT] AI take-over requested ^(difficulty %DIFF%^). Waiting for the game...
) else (
  echo [WAIT] AI take-over requested ^(difficulty %DIFF%^).
)
> "%REQUEST%" echo takeover %DIFF%
echo Open the game and start a skirmish, then run tools\ai-status.bat to check.
endlocal
