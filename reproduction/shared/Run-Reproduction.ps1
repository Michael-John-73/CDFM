[CmdletBinding()]
param(
    [ValidateSet('portable', 'cuda')][string]$Engine = 'portable',
    [string]$Python = 'python',
    [string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
if (-not $OutputDirectory) {
    $leaf = 'MBRS-{0}-{1}' -f $Engine, (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    $OutputDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) $leaf
}
$elapsed = [System.Diagnostics.Stopwatch]::StartNew()
& $Python -I -B -u -X utf8 (Join-Path $PSScriptRoot 'reproduce.py') --engine $Engine --out $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw "Reproduction failed. Exit code $LASTEXITCODE" }
$report = Join-Path $OutputDirectory 'report.json'
$check = Get-Content -LiteralPath $report -Raw -Encoding utf8 | ConvertFrom-Json
if ($check.status -ne 'MATCH' -or $check.rank_digests_matched -ne 18) {
    throw 'Results were written without a complete verification.'
}
Write-Output ('Finished {0} in {1:N1} s' -f $Engine, $elapsed.Elapsed.TotalSeconds)
Write-Output (Resolve-Path -LiteralPath $report).Path
