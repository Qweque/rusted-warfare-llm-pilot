param(
  [int]$Port = 41236,
  [string]$LogDir = "C:\Users\Qweque\Desktop\rusted-warfare-llm-pilot-main\agent\logs-bot",
  [int]$SnapshotMs = 1000,
  [switch]$Visible
)
# Launches an additional Rusted Warfare instance with its own agent port and
# admin directory.  Use it for a bot client that joins a server as a normal
# player: the host sees one more client, and the bot reads/operates through its
# own bridge port.  The first instance keeps port 41234.
$game = 'D:\SteamLibrary\steamapps\common\Rusted Warfare'
$agent = 'C:\Users\Qweque\Desktop\rusted-warfare-llm-pilot-main\agent\dist\rw-rebuild-agent.jar'
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }
$opts = "log=$LogDir\rw-rebuild-agent.log,port=$Port,adminDir=$LogDir,allowMultiplayer=true,snapshotMs=$SnapshotMs"
$argList = @(
  "-javaagent:$agent=$opts",
  '-Xmx1000M',
  '-Dfile.encoding=UTF-8',
  '-Djava.library.path=.',
  '-cp',
  'game-lib.jar;libs/*',
  'com.corrodinggames.rts.java.Main'
)
$style = if ($Visible) { 'Normal' } else { 'Hidden' }
$p = Start-Process -FilePath "$game\jvm64\bin\java.exe" -WorkingDirectory $game `
  -ArgumentList $argList -RedirectStandardOutput "$LogDir\game-stdout.log" `
  -RedirectStandardError "$LogDir\game-stderr.log" -WindowStyle $style -PassThru
Write-Output ("pid=" + $p.Id + " port=" + $Port + " adminDir=" + $LogDir)
