# Resume the M9 queue: completed/evaluated jobs are validated and skipped; interrupted training resumes
# from its last 5-epoch state. Refuses to start if a runner is alive.
$exp = "F:\BiomedCCPL\experiments\ccpl_class_balanced_learning_v1"
if (Test-Path "$exp\RUNNER.lock") {
  $l = Get-Content "$exp\RUNNER.lock" -Raw | ConvertFrom-Json
  if (Get-Process -Id $l.pid -ErrorAction SilentlyContinue) { "runner already active pid=$($l.pid)"; exit 0 }
}
& "$exp\start_runner.ps1"
