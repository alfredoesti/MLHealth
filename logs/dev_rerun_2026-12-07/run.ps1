# Rerun of temporal adaptation and M6 with fixed per-pair hyper-parameters (logbook Session 20).
# Runs from the detached worktree C:\dev\MLSalud_run (main at launch), results in its results/.
$ErrorActionPreference = 'Continue'
$Run = 'C:\dev\MLSalud_run'
$Py = 'C:\dev\MLSalud\.venv\Scripts\python.exe'
$Dir = 'C:\dev\MLSalud\logs\dev_rerun_2026-12-07'
$Chain = Join-Path $Dir '00_chain.log'
$env:MLSALUD_DATA_DIR = 'D:\DRIAMS'; $env:OMP_NUM_THREADS = '1'; $env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = (Join-Path $Run 'src')
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
function Write-Chain($m) { "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File $Chain -Append -Encoding utf8 }
Write-Chain "rerun started; worktree $Run at $(git -C $Run rev-parse --short HEAD); MLSALUD_DATA_DIR=D:\DRIAMS OMP_NUM_THREADS=1"
$steps = @(
  @{ Name = '01_m4_adaptation_temporal'; Args = '-m amr_maldi.adaptation --config configs/m4_adaptation_temporal.yaml --mode temporal' },
  @{ Name = '02_m6_interpret'; Args = '-m amr_maldi.interpret_run --config configs/m6_interpret.yaml' }
)
foreach ($s in $steps) {
  $log = Join-Path $Dir ($s.Name + '.log')
  Write-Chain "START $($s.Name): python $($s.Args)"
  $t0 = Get-Date
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = Join-Path $env:SystemRoot 'System32\cmd.exe'
  $psi.Arguments = '/s /c ""' + $Py + '" ' + $s.Args + ' > "' + $log + '" 2>&1"'
  $psi.WorkingDirectory = $Run; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
  $p = [System.Diagnostics.Process]::Start($psi); $p.WaitForExit()
  $state = if ($p.ExitCode -eq 0) { 'OK' } else { 'FAILED' }
  Write-Chain "END $($s.Name): $state (exit $($p.ExitCode), $(((Get-Date) - $t0).ToString('hh\:mm\:ss')))"
}
Write-Chain 'DONE'
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
