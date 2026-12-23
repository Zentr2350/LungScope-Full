param([string]$Python="python",[switch]$RebuildTZ)
$ErrorActionPreference="Stop"
$projectRoot=Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
 if($RebuildTZ){
  & $Python docs/source/template_tz/build_tz.py
  if($LASTEXITCODE -ne 0){throw "Template-based specification generation failed"}
  & (Join-Path $projectRoot "docs/source/native.ps1") -Names @("tz","tz_annex")
  Copy-Item -LiteralPath docs/source/tz.docx -Destination docs/ТЗ_Самохвалов.docx -Force
  Copy-Item -LiteralPath docs/source/tz.pdf -Destination docs/ТЗ_Самохвалов.pdf -Force
 }
 & $Python docs/source/graphs.py
 if($LASTEXITCODE -ne 0){throw "Diagram generation failed"}
 & $Python docs/source/render_study_diagram.py
 if($LASTEXITCODE -ne 0){throw "Study diagram generation failed"}
 & $Python docs/source/plot_results.py
 if($LASTEXITCODE -ne 0){throw "Learning curve generation failed"}
 & $Python docs/source/build.py
 if($LASTEXITCODE -ne 0){throw "Document generation failed"}
 & (Join-Path $projectRoot "docs/source/native.ps1") -Names @("rpz")
 Push-Location (Join-Path $projectRoot "docs/TeX")
 try {
  & tectonic -c minimal --keep-logs --keep-intermediates main.tex
  if($LASTEXITCODE -ne 0){throw "TeX compilation failed"}
 } finally {Pop-Location}
 Copy-Item -LiteralPath docs/source/rpz.docx -Destination docs/РПЗ_Самохвалов.docx -Force
 Copy-Item -LiteralPath docs/source/rpz.pdf -Destination docs/РПЗ_Самохвалов.pdf -Force
} finally {Pop-Location}
