$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    $SystemPython = Get-Command python -ErrorAction SilentlyContinue
    if (-not $SystemPython) {
        throw "Python 3.11+ is required. Install Python and add it to PATH."
    }

    $PythonVersionText = (& $SystemPython.Source --version 2>&1) -replace "^Python ", ""
    if ([version]$PythonVersionText -lt [version]"3.11") {
        throw "Python 3.11 or newer is required; found $PythonVersionText."
    }

    $Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) {
        & $SystemPython.Source -m venv (Join-Path $RepoRoot ".venv")
        if ($LASTEXITCODE -ne 0) { throw "Could not create the local Python environment." }
    }

    & $Python -c "import fastapi, httpx, pandas, pydantic_settings, sklearn, uvicorn"
    if ($LASTEXITCODE -ne 0) {
        & $Python -m pip install -r requirements-app.txt
        if ($LASTEXITCODE -ne 0) { throw "Could not install the application dependencies." }
    }

    $Node = Get-Command node -ErrorAction SilentlyContinue
    $Pnpm = Get-Command pnpm -ErrorAction SilentlyContinue
    if (-not $Node -or -not $Pnpm) {
        throw "Node.js and pnpm are required to build the frontend."
    }
    $NodeVersionText = (& $Node.Source --version) -replace "^v", ""
    $NodeVersion = [version]$NodeVersionText
    $SupportedNode = ($NodeVersion.Major -eq 20 -and $NodeVersion.Minor -ge 19) -or
        ($NodeVersion.Major -eq 22 -and $NodeVersion.Minor -ge 12) -or
        ($NodeVersion.Major -gt 22)
    if (-not $SupportedNode) {
        throw "Use Node.js 20.19+, 22.12+, or a newer supported major version."
    }

    if (-not (Test-Path (Join-Path $RepoRoot "frontend\node_modules"))) {
        & $Pnpm.Source --dir frontend install --frozen-lockfile
        if ($LASTEXITCODE -ne 0) { throw "Could not install frontend dependencies." }
    }
    & $Pnpm.Source --dir frontend build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }

    $env:MARKET_DATA_DIR = Join-Path $RepoRoot "data"
    $env:PREDICTION_RUNS_DIR = Join-Path $RepoRoot "data\runs"
    $env:BOOTSTRAP_MARKET_DATA = "true"

    Write-Host "BIST AI Lab: http://127.0.0.1:8000/#live"
    Write-Host "API docs:    http://127.0.0.1:8000/docs"
    Write-Host "Stop the demo with Ctrl+C."
    & $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
}
finally {
    Pop-Location
}
