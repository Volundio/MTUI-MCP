$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Write-Host "=== 1. Syncing MTUI-MCP environment via uv ===" -ForegroundColor Cyan
uv sync --directory $ProjectRoot

Write-Host "`n=== 2. Checking MTUI-MCP tools & warm manga-translator-ui worker ===" -ForegroundColor Cyan
& "$ProjectRoot\.venv\Scripts\python.exe" -c "from mtui_mcp.server import mtui_status; print(mtui_status(warm_up_worker=True))"

Write-Host "`n=== 3. Running test suite ===" -ForegroundColor Cyan
& "$ProjectRoot\.venv\Scripts\python.exe" -m pytest "$ProjectRoot\tests" -v
