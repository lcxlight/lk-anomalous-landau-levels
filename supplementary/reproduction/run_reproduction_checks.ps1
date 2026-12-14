param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path,
    [string]$PythonExe = "python",
    [string]$PdfPython = ""
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Push-Location $Root
try {
    & $PythonExe "code/figure-reproduction/verify_data.py"
    if ($LASTEXITCODE -ne 0) { throw "Data verification failed" }
    $runnerArgs = @("code/figure-reproduction/run_reproduction.py")
    if ($PdfPython) { $runnerArgs += @("--pdf-python", $PdfPython) }
    & $PythonExe @runnerArgs
    if ($LASTEXITCODE -ne 0) { throw "Scratch reproduction failed" }
    & $PythonExe "supplementary/reproduction/check_current_count_refs.py"
    if ($LASTEXITCODE -ne 0) { throw "Current counting/reference checks failed" }
    if (Get-Command wolframscript -ErrorAction SilentlyContinue) {
        foreach ($script in @("check_deeper_equation_audit.wls", "check_appendix_C3_effective_mass.wls", "check_current_resubmission_signs.wls")) {
            & wolframscript -file ("supplementary/reproduction/" + $script)
            if ($LASTEXITCODE -ne 0) { throw "Wolfram check failed: $script" }
        }
    } else {
        Write-Warning "wolframscript unavailable; symbolic checks were not rerun"
    }
} finally { Pop-Location }
