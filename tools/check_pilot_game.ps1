param([int]$Port = 41236, [int]$Seconds = 30)
$deadline = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $deadline) {
  $p = Get-CimInstance Win32_Process -Filter "Name='java.exe'" |
    Where-Object { $_.CommandLine -like '*rw-rebuild-agent-pilot.jar*' }
  if (-not $p) {
    Write-Output 'NOT_RUNNING'
    exit 1
  }
  $client = New-Object System.Net.Sockets.TcpClient
  try {
    $client.Connect('127.0.0.1', $Port)
    Write-Output ("ALIVE pid=" + ($p.ProcessId -join ',') + " port=up")
    exit 0
  } catch {
  } finally {
    $client.Close()
  }
  Start-Sleep -Milliseconds 750
}
Write-Output 'TIMEOUT_NO_PORT'
exit 2
