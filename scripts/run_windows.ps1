# Windows 11 快捷启动脚本
# 常用一键启动示例：
#   双人成行: .\scripts\run_windows.ps1 -Preset it_takes_two
#   胡闹厨房: .\scripts\run_windows.ps1 -Preset overcooked -AiRole "Player 2 chef with blue ring"
#   土豆兄弟: .\scripts\run_windows.ps1 -Preset brotato -AiRole "Player 2 potato (blue indicator)"
#   真人快打: .\scripts\run_windows.ps1 -Preset mortal_kombat

param(
    [ValidateSet("it_takes_two", "overcooked", "brotato", "mortal_kombat", "coop_action", "solo_action")]
    [string]$Preset = "it_takes_two",
    [string]$Game = "",
    [ValidateSet("", "shared", "left", "right", "top", "bottom")]
    [string]$Layout = "",
    [string]$AiRole = "",
    [string]$Model = "gemini-3.5-flash-lite",
    [switch]$Demo
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\xbox-ai-player.exe")) {
    Write-Error "尚未初始化环境，请先运行 .\scripts\setup_windows.ps1"
}

$argsList = @(
    "--browser", "msedge",
    "run",
    "--preset", $Preset,
    "--model", $Model
)

if ($Game -ne "") {
    $argsList += @("--game", $Game)
}
if ($Layout -ne "") {
    $argsList += @("--coop-layout", $Layout)
}
if ($AiRole -ne "") {
    $argsList += @("--ai-role", $AiRole)
}
if ($Demo) {
    $argsList += "--demo"
}

& ".\.venv\Scripts\xbox-ai-player.exe" @argsList
