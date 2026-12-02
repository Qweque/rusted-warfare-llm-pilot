param(
  [int]$Port = 41236,
  [string]$LogDir = "",
  [int]$SnapshotMs = 200,
  [switch]$Visible
)
# Launches a separate Rusted Warfare instance for the bot client.  The bot is an
# ordinary multiplayer client: the host sees one more normal player, and the bot
# talks to its own local agent port (default 41236, host instance keeps 41234).
#
# Order of operations:
#   1. Run this script to start the bot instance (hidden by default, no focus steal).
#   2. The user manually joins the external server room in the bot window and
#      picks a player slot.
#   3. Then run bridge/bot_runner.py against this instance.
# Do not auto-click the lobby: joining and slot selection stay manual UI steps.

$repo = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($LogDir)) {
  $LogDir = Join-Path $repo 'agent\logs-bot'
}

$game = 'D:\SteamLibrary\steamapps\common\Rusted Warfare'
$jar = Join-Path $repo 'agent\dist\rw-rebuild-agent.jar'
$java = Join-Path $game 'jvm64\bin\java.exe'

if (-not (Test-Path -LiteralPath $jar)) {
  throw "Agent jar not found: $jar"
}
if (-not (Test-Path -LiteralPath $java)) {
  throw "Game JVM not found: $java"
}
if (-not (Test-Path -LiteralPath $LogDir)) {
  New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}
$LogDir = (Resolve-Path -LiteralPath $LogDir).Path

$agentLog = Join-Path $LogDir 'rw-rebuild-agent.log'
$opts = "log=$agentLog,port=$Port,adminDir=$LogDir,allowMultiplayer=true,snapshotMs=$SnapshotMs"
$argList = @(
  "-javaagent:$jar=$opts",
  '-Xmx1000M',
  '-Dfile.encoding=UTF-8',
  '-Djava.library.path=.',
  '-cp',
  'game-lib.jar;libs/*',
  'com.corrodinggames.rts.java.Main'
)

$style = if ($Visible) { 'Normal' } else { 'Hidden' }
$p = Start-Process -FilePath $java -WorkingDirectory $game -ArgumentList $argList `
  -RedirectStandardOutput (Join-Path $LogDir 'game-stdout.log') `
  -RedirectStandardError (Join-Path $LogDir 'game-stderr.log') `
  -WindowStyle $style -PassThru

Write-Output ("pid=" + $p.Id + " port=" + $Port + " logDir=" + $LogDir)
Write-Output 'Next: join the external server room manually in the bot window, then run bridge.bot_runner.'
