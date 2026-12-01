param([ValidatePattern('^[0-9]+$')][string]$JobId, [ValidateRange(1024,65535)][int]$Port=8765)
$ErrorActionPreference = 'Stop'
$remote = 'ha819187.ucf@hpg.rc.ufl.edu'
$repo = '/blue/juwang.ucf/ha819187.ucf/research/veer-llm-engine-upgrades'
$key = Join-Path $env:USERPROFILE '.ssh/id_ed25519_hipergator'
$options = @('-T','-i',$key,'-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3')
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    $current = $null
    try { $current = Invoke-RestMethod "http://127.0.0.1:$Port/state" -TimeoutSec 2 } catch {}
    if ($current.project -eq 'veer-llm-engine-upgrades' -and $current.job -and (!$JobId -or $current.job -eq $JobId) -and $current.stage -notin @('Session offline','Stopped','Failed')) {
        Write-Host "Demo job $($current.job) is already available at http://127.0.0.1:$Port/"
        return
    }
    throw "Local port $Port is busy. Choose another with -Port."
}
if (-not $JobId) {
    $jobs = @(& ssh @options $remote "squeue -h -u ha819187.ucf -n veer-upgrade-demo -t RUNNING,PENDING -o %i")
    if ($LASTEXITCODE) { throw 'Could not query Slurm.' }
    if ($jobs.Count -gt 1) { throw 'Multiple demo jobs exist. Choose one with -JobId.' }
    if ($jobs.Count -eq 1) { $JobId = $jobs[0].Trim() }
    else {
        $JobId = (& ssh @options $remote "cd '$repo' && sbatch --parsable veer-demo/demo.sbatch")
        if ($LASTEXITCODE) { throw 'Slurm submission failed.' }
    }
}
if ($JobId -notmatch '^[0-9]+$') { throw "Unexpected job ID: $JobId" }
$sock = "/tmp/veer-$([guid]::NewGuid().ToString('N')).sock"
Write-Host "Demo job $JobId | http://127.0.0.1:$Port/ | Keep this SSH connection open."
& ssh @options -o ExitOnForwardFailure=yes -L "127.0.0.1:${Port}:$sock" $remote "cd '$repo' && exec .venv/bin/python veer-demo/gateway.py $JobId $sock"
exit $LASTEXITCODE
