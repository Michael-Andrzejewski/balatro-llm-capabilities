param(
  [Parameter(Mandatory=$true)][string]$Action,
  [string]$File = "",
  [string]$Name = "",
  [int]$TimeoutSec = 180
)

$INBOX_ID = "[REDACTED_DRIVE_ID]"
$DONE_ID  = "[REDACTED_DRIVE_ID]"
$WS_ID    = "[REDACTED_DRIVE_ID]"
$HB_ID    = "[REDACTED_DRIVE_ID]"
$LIVE_ID  = "[REDACTED_DRIVE_ID]"
$STATUS_ID= "[REDACTED_DRIVE_ID]"
$PROJ     = "<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8"

function Retry-Drive {
  param([scriptblock]$Block, [int]$MaxTries = 8)
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    for ($i = 1; $i -le $MaxTries; $i++) {
      $out = & $Block 2>&1
      $code = $LASTEXITCODE
      $txt = ($out | Out-String)
      if ($code -eq 0) {
        return $txt
      }
      if ($txt -match "RATE_LIMIT_EXCEEDED|403|Quota exceeded|500|502|503|504|timeout|wsarecv|forcibly closed|connection reset|EOF") {
        $wait = 10 + ($i * 2)
        Write-Warning "[Retry-Drive $i/$MaxTries] Rate limit/transient error, sleeping ${wait}s..."
        Start-Sleep -Seconds $wait
      } else {
        throw "gdrive failed (exit $code): $txt"
      }
    }
    throw "gdrive failed after $MaxTries retries"
  } finally {
    $ErrorActionPreference = $prevEap
  }
}

if ($Action -eq "upload_ws") {
  $res = Retry-Drive { gdrive mutate upload $File --parent $WS_ID --json }
  Write-Output $res
  exit 0
}

if ($Action -eq "send_wait") {
  $baseName = Split-Path -Leaf $File
  Write-Host "[RPC] Uploading $baseName to inbox..."
  $up = Retry-Drive { gdrive mutate upload $File --parent $INBOX_ID --json }
  $t0 = Get-Date
  $doneFileId = $null
  $outPath = Join-Path "$PROJ\logs" ("done_" + $baseName)
  $pollDelays = @(4, 6, 8, 12, 20, 30)
  $pollIdx = 0
  while (((Get-Date) - $t0).TotalSeconds -lt $TimeoutSec) {
    $sleepSec = $pollDelays[[Math]::Min($pollIdx, $pollDelays.Length - 1)]
    $pollIdx++
    Start-Sleep -Seconds $sleepSec
    if (-not $doneFileId) {
      $srch = Retry-Drive { gdrive readonly search --parent-id $DONE_ID --name-exact $baseName --json }
      $arr = $srch | ConvertFrom-Json
      if ($arr -and $arr.Count -gt 0) {
        $doneFileId = $arr[0].id
      }
    }
    if ($doneFileId) {
      $null = Retry-Drive { gdrive readonly download $doneFileId --out $outPath }
      $raw = Get-Content $outPath -Raw -Encoding UTF8
      if ($raw) {
        try {
          $obj = $raw | ConvertFrom-Json
          if ($obj.status -and $obj.status -ne "running") {
            Write-Host "[RPC] $baseName finished with status=$($obj.status) rc=$($obj.returncode) elapsed=$([int]((Get-Date)-$t0).TotalSeconds)s"
            Write-Output $raw
            exit 0
          }
        } catch {
          # partial write, retry next tick
        }
      }
    }
  }
  Write-Error "Timeout waiting for $baseName after ${TimeoutSec}s"
  exit 2
}

if ($Action -eq "hb") {
  $outPath = Join-Path "$PROJ\logs" "heartbeat.json"
  $null = Retry-Drive { gdrive readonly download $HB_ID --out $outPath }
  Get-Content $outPath -Raw
  exit 0
}

if ($Action -eq "live") {
  $outPath = Join-Path "$PROJ\logs" "rpc_live.log"
  $null = Retry-Drive { gdrive readonly download $LIVE_ID --out $outPath }
  Get-Content $outPath -Tail 80
  exit 0
}

if ($Action -eq "wait_done") {
  $baseName = $Name
  $t0 = Get-Date
  $doneFileId = $null
  $outPath = Join-Path "$PROJ\logs" ("done_" + $baseName)
  while (((Get-Date) - $t0).TotalSeconds -lt $TimeoutSec) {
    if (-not $doneFileId) {
      $srch = Retry-Drive { gdrive readonly search --parent-id $DONE_ID --name-exact $baseName --json }
      $arr = $srch | ConvertFrom-Json
      if ($arr -and $arr.Count -gt 0) {
        $doneFileId = $arr[0].id
      }
    }
    if ($doneFileId) {
      $null = Retry-Drive { gdrive readonly download $doneFileId --out $outPath }
      $raw = Get-Content $outPath -Raw -Encoding UTF8
      if ($raw) {
        try {
          $obj = $raw | ConvertFrom-Json
          if ($obj.status -and $obj.status -ne "running") {
            Write-Host "[RPC] $baseName finished with status=$($obj.status) rc=$($obj.returncode)"
            Write-Output $raw
            exit 0
          }
        } catch {}
      }
    }
    Start-Sleep -Seconds 5
  }
  Write-Error "Timeout waiting for $baseName"
  exit 2
}
