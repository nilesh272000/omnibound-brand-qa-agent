# The requests shown in the video, in order (Windows PowerShell).
# Service must be running. Usage (from the project folder):
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 data\acme_corpus_text.json
param([string]$Corpus = "data\acme_corpus.json", [string]$Base = "http://localhost:8000")

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$QNormal  = '{"question": "What do reviewers say about Asana''s pricing compared to Trello?"}'
$QOffTopic = '{"question": "What is the capital of France?"}'

function Show($obj) { $obj | ConvertTo-Json -Depth 10 | Write-Host }
function Step($title) { Write-Host "`n=== $title ===" -ForegroundColor Cyan; Read-Host "(press Enter)" | Out-Null }
function Post($path, $body) {
  try {
    Show (Invoke-RestMethod -Method Post -Uri "$Base$path" -ContentType "application/json; charset=utf-8" `
          -Body ([System.Text.Encoding]::UTF8.GetBytes($body)))
  } catch {
    Write-Host "HTTP $($_.Exception.Response.StatusCode.value__)" -ForegroundColor Yellow
    Write-Host $_.ErrorDetails.Message
  }
}
$CorpusBody = Get-Content $Corpus -Raw -Encoding UTF8

Step "1. Health"
Show (Invoke-RestMethod "$Base/health")

Step "2a. Ingest corpus for tenant acme"
Post "/tenants/acme/ingest" $CorpusBody
Start-Sleep 8   # Pinecone stats are eventually consistent
Show (Invoke-RestMethod "$Base/tenants/acme/stats")

Step "2b. Ingest the SAME corpus again (count must not grow)"
Post "/tenants/acme/ingest" $CorpusBody
Start-Sleep 8
Show (Invoke-RestMethod "$Base/tenants/acme/stats")

Step "3. Ask - normal question (acme)"
Post "/tenants/acme/ask" $QNormal

Step "4. Ask - off-topic question (acme)"
Post "/tenants/acme/ask" $QOffTopic

Step "5. Ask - same normal question as tenant globex"
Post "/tenants/globex/ask" $QNormal

Step "Bonus: unreachable URL -> clear error"
Post "/tenants/acme/ingest" '{"documents":[{"url":"https://does-not-exist.invalid/x","brand":"Asana"}]}'
