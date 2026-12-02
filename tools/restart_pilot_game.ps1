# Restart the main bot game instance (pilot jar) so a rebuilt javaagent loads.
param(
  [int]$Port = 41236,
  [string]$LogDir = "",
  [string]$Jar = "",
  [int]$SnapshotMs = 33,
  [switch]$Visible
)
$repo = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($LogDir)) {
  $LogDir = Join-Path $repo 'agent\logs-bot'
}
if ([string]::IsNullOrWhiteSpace($Jar)) {
  $Jar = Join-Path $repo 'agent\dist\rw-rebuild-agent-pilot.jar'
}

$game = 'D:\SteamLibrary\steamapps\common\Rusted Warfare'
$java = Join-Path $game 'jvm64\bin\java.exe'
$nextJar = Join-Path $repo 'agent\dist\rw-rebuild-agent-next.jar'
if (Test-Path -LiteralPath $nextJar) {
  Copy-Item -LiteralPath $nextJar -Destination $Jar -Force
}

Get-CimInstance Win32_Process -Filter "Name='java.exe'" |
  Where-Object { $_.CommandLine -like "*rw-rebuild-agent-pilot.jar*" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep -Seconds 3

$agentLog = Join-Path $LogDir 'rw-rebuild-agent.log'
$opts = "log=$agentLog,port=$Port,adminDir=$LogDir,allowMultiplayer=true,snapshotMs=$SnapshotMs"
$argList = @(
  "-javaagent:$Jar=$opts",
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
Write-Output ("pid=" + $p.Id + " port=" + $Port + " jar=" + $Jar)
