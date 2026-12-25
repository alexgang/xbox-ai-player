# Windows 11 一键环境安装脚本
# 在 PowerShell 中运行: .\scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== Xbox AI Player (Windows 11) Setup ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "未检测到 Python，请先安装 Python 3.10+ (https://www.python.org/downloads/windows/) 并勾选 Add Python to PATH。"
}

python --version

if (-not (Test-Path ".venv")) {
    Write-Host "创建虚拟环境 .venv ..." -ForegroundColor Yellow
    python -m venv .venv
}

Write-Host "安装依赖包 ..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Write-Host "检查 Playwright 浏览器 (Windows 11 默认直接复用系统 Edge，无需额外下载大镜像) ..." -ForegroundColor Yellow
Write-Host "如需备用 Chromium，可手动执行: .\.venv\Scripts\playwright.exe install chromium" -ForegroundColor Gray

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "已生成 .env 配置文件，请编辑 .env 填入你的 GEMINI_API_KEY！" -ForegroundColor Green
}

Write-Host "`n安装完成！建议按以下 3 步体验：" -ForegroundColor Green
Write-Host "  1) 自检虚拟手柄:  .\.venv\Scripts\xbox-ai-player.exe test-pad"
Write-Host "  2) 首次登录串流:  .\.venv\Scripts\xbox-ai-player.exe login"
Write-Host "  3) 启动双人合作:  .\scripts\run_windows.ps1 -Game 'It Takes Two' -Layout right"
