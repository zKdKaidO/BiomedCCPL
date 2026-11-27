# Inspect runner status (read-only).
$exp = "F:\BiomedCCPL\experiments\ccpl_knowledge_guided_v1"
$s = Get-Content "$exp\STATUS.json" -Raw | ConvertFrom-Json
$alive = $null -ne (Get-Process -Id $s.pid -ErrorAction SilentlyContinue)
"state=$($s.state) pid=$($s.pid) alive=$alive completed=$($s.completed_count)/15 failed=$(@($s.failed).Count) heartbeat=$($s.heartbeat_utc)"
if ($s.current) { "current=$($s.current.run_id) epoch=$($s.current.epoch) step=$($s.current.global_step)/$($s.current.total_steps) stage=$($s.current.stage) sccm=$($s.current.last.loss_sccm) kdsp=$($s.current.last.loss_kdsp) loss=$($s.current.last.loss_total)" }
"gpu_memory_used_mib=$($s.gpu_memory_used_mib)"
Get-Content "$exp\logs\runner.log" -Tail 5
