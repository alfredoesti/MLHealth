# SINGLE final evaluation (pre-registered in logbook Session 24). Runs each step once.
# Waits for the development rerun (logs/dev_rerun_2026-12-07) to finish, so both do not
# compete for the CPU. Runs from the detached worktree C:\dev\MLSalud_final (frozen commit).
$ErrorActionPreference = 'Continue'
$Run = 'C:\dev\MLSalud_final'
$Py = 'C:\dev\MLSalud\.venv\Scripts\python.exe'
$Dir = 'C:\dev\MLSalud\logs\final_eval_2026-12-07'
$Chain = Join-Path $Dir '00_chain.log'
$DevLog = 'C:\dev\MLSalud\logs\dev_rerun_2026-12-07\00_chain.log'
$env:MLSALUD_DATA_DIR = 'D:\DRIAMS'; $env:OMP_NUM_THREADS = '1'; $env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = (Join-Path $Run 'src')
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
function Write-Chain($m) { "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File $Chain -Append -Encoding utf8 }
Write-Chain "final evaluation queued; worktree $Run at $(git -C $Run rev-parse HEAD)"
while (-not (Select-String -Path $DevLog -Pattern 'DONE' -Quiet)) { Start-Sleep 60 }
Write-Chain 'development rerun finished; starting'
$steps = @(
  @{ Name = '01_final_temporal'; Args = 'scripts/final_evaluation.py --config configs/m4_final.yaml --mode temporal --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_temporal.csv' },
  @{ Name = '02_final_external'; Args = 'scripts/final_evaluation.py --config configs/m4_final.yaml --mode external --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_external.csv' },
  @{ Name = '03_adaptation_hospital'; Args = '-m amr_maldi.adaptation --config configs/m4_adaptation_hospital.yaml --mode hospital --confirm-final-evaluation' },
  @{ Name = '04_site_shortcut'; Args = '-m amr_maldi.interpret_run --config configs/m6_interpret.yaml --site-shortcut --confirm-final-evaluation' }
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
