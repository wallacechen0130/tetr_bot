# 從任何目錄執行本專案的 Python 模組（自動切到專案根目錄並使用 .venv）
#
# 用法：
#   C:\Users\Walla\tetr\run.ps1 scripts.sync_drive --list-drives
#   C:\Users\Walla\tetr\run.ps1 scripts.sync_drive --direction from_drive --subdirs checkpoints,runs
#   .\run.ps1 scripts.train_il --epochs 3
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Module,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    Write-Warning "找不到 $python，改用系統的 python（建議先建立 .venv）"
    $python = "python"
}

Push-Location $root
try {
    Write-Host "專案目錄：$root" -ForegroundColor DarkGray
    & $python -m $Module @Rest
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $code
