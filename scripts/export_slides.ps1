$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$deckPath = Join-Path $projectRoot 'docs\期末汇报.pptx'
$pdfPath = Join-Path $projectRoot 'docs\期末汇报.pdf'
$previewPath = Join-Path $projectRoot '.runtime\slide_previews'
New-Item -ItemType Directory -Path $previewPath -Force | Out-Null
$wasRunning = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$pptApp = New-Object -ComObject PowerPoint.Application
$presentation = $null
try {
    $presentation = $pptApp.Presentations.Open($deckPath, $true, $false, $false)
    $presentation.SaveAs($pdfPath, 32)
    $presentation.Export($previewPath, 'PNG', 1280, 720)
    Write-Output "Exported $($presentation.Slides.Count) slides to PDF and PNG."
} finally {
    if ($null -ne $presentation) { $presentation.Close() }
    if (-not $wasRunning) { $pptApp.Quit() }
}
