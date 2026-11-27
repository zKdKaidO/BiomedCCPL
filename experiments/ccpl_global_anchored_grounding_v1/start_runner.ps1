# Launch the M8 queue (15 train + 15 eval) as a detached process that survives the launching session.
$ErrorActionPreference = "Stop"
$exp = "F:\BiomedCCPL\experiments\ccpl_global_anchored_grounding_v1"
$py = "F:\BiomedCCPL\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$exp\logs" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = "$exp\logs\runner.$stamp.stdout.log"
$err = "$exp\logs\runner.$stamp.stderr.log"
$cmd = "cmd.exe /c cd /d F:\BiomedCCPL && set PYTHONUNBUFFERED=1 && `"$py`" `"$exp\runner.py`" --execute 1> `"$out`" 2> `"$err`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = "F:\BiomedCCPL" }
if ($r.ReturnValue -ne 0) { throw "Process creation failed: $($r.ReturnValue)" }
"launcher_pid=$($r.ProcessId) stdout=$out stderr=$err"
