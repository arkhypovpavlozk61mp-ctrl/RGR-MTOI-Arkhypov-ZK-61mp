# Усі експерименти з 1D CNN. Запуск із папки ргр\src:
#   powershell -ExecutionPolicy Bypass -File .\run_cnn_experiments.ps1
# Лог пишеться в ..\results\cnn\run_log.txt
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force ..\results\cnn | Out-Null
$log = "..\results\cnn\run_log.txt"

py -3.12 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0))" | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "CUDA недоступна - перевірте драйвер / Python 3.12" }

$runs = @(
    "--split subject --channels all",      # основний експеримент
    "--split subject --channels totals",   # ablation: 2 канали сумарної сили
    "--split subject --channels sensors",  # ablation: лише 16 сенсорів
    "--split record  --channels all",      # leakage: поділ за записами
    "--split window  --channels all"       # leakage: поділ за вікнами
)
foreach ($r in $runs) {
    Write-Host "`n>>> $r" -ForegroundColor Cyan
    py -3.12 04_cnn.py $r.Split(" ", [StringSplitOptions]::RemoveEmptyEntries) | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "Помилка в запуску: $r" }
}
Write-Host "`nГотово. Результати в ..\results\cnn" -ForegroundColor Green
