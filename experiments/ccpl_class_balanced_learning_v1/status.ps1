# Inspect M9 runner status (read-only). STATUS.json is opened with FileShare ReadWrite|Delete so the
# runner's atomic os.replace never hits a Windows sharing violation; runner.log tail is the primary progress view.
$exp = "F:\BiomedCCPL\experiments\ccpl_class_balanced_learning_v1"
function Read-Shared($p) {
  $fs = [System.IO.File]::Open($p, 'Open', 'Read', [System.IO.FileShare]'ReadWrite, Delete')
  try { (New-Object System.IO.StreamReader($fs)).ReadToEnd() } finally { $fs.Dispose() }
}
try {
  $s = Read-Shared "$exp\STATUS.json" | ConvertFrom-Json
  $alive = $null -ne (Get-Process -Id $s.pid -ErrorAction SilentlyContinue)
  "state=$($s.state) pid=$($s.pid) alive=$alive trained=$($s.trained_count)/15 evaluated=$($s.evaluated_count)/15 failed=$(@($s.failed).Count) heartbeat=$($s.heartbeat_utc)"
  if ($s.current) { "current=$($s.current.phase) $($s.current.run_id) epoch=$($s.current.epoch) stage=$($s.current.stage) updates=$($s.current.updates)/$($s.current.total_updates) presentations=$($s.current.presentations)" }
} catch { "STATUS.json unavailable right now ($($_.Exception.Message)); see runner.log" }
Get-Content "$exp\logs\runner.log" -Tail 5 -ErrorAction SilentlyContinue
