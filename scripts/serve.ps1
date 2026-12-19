# Puts Wearlens online from this machine: builds the website, starts the backend serving it (no
# reload, API docs off), then opens a Cloudflare tunnel to it and prints the public https address.
#
#   powershell -ExecutionPolicy Bypass -File scripts\serve.ps1            # quick tunnel (new address each start)
#   powershell -ExecutionPolicy Bypass -File scripts\serve.ps1 -Tunnel wearlens   # your named tunnel (fixed address)
#   powershell -ExecutionPolicy Bypass -File scripts\serve.ps1 -NoTunnel  # only http://localhost:8000
#
# Stop the development servers first (scripts\dev.ps1): both use port 8000 and the same data.
# The site is online while this window is open and the laptop is awake. Ctrl+C stops it all.
param(
    [string]$Tunnel = "",   # a named tunnel made with `cloudflared tunnel create` (needs a domain on Cloudflare)
    [switch]$NoTunnel,
    [switch]$NoBuild,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Port $Port is in use (the development backend?). Stop it first." -ForegroundColor Red
    exit 1
}

if (-not $NoBuild) {
    Write-Host "Building the website..."
    Push-Location "$root\frontend"
    try { npm run build; if ($LASTEXITCODE) { throw "the website build failed" } } finally { Pop-Location }
}

$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared -and (Test-Path "$root\ml\vendor\cloudflared\cloudflared.exe")) {
    $cloudflared = "$root\ml\vendor\cloudflared\cloudflared.exe"
}
if (-not $NoTunnel -and -not $cloudflared) {
    Write-Host "cloudflared isn't installed: winget install --id Cloudflare.cloudflared  (or run with -NoTunnel)" -ForegroundColor Red
    exit 1
}

$env:API_DOCS = "false"
$backend = Start-Process -PassThru -NoNewWindow -WorkingDirectory "$root\backend" `
    -FilePath "$root\backend\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port", "--proxy-headers", "--no-server-header"
$tunnel = $null
try {
    # wait for the backend to answer
    $up = $false
    foreach ($i in 1..60) {
        try { Invoke-WebRequest "http://127.0.0.1:$Port/api/config" -UseBasicParsing -TimeoutSec 2 | Out-Null; $up = $true; break } catch { Start-Sleep 1 }
    }
    if (-not $up) { throw "the backend didn't start" }
    Write-Host "Wearlens is running at http://localhost:$Port" -ForegroundColor Green

    if ($NoTunnel) {
        Wait-Process -Id $backend.Id
    } elseif ($Tunnel) {
        Write-Host "Opening your tunnel '$Tunnel' (its address is the hostname you routed to it)."
        & $cloudflared tunnel run --url "http://127.0.0.1:$Port" $Tunnel
    } else {
        $log = Join-Path $env:TEMP "wearlens-tunnel.log"
        Remove-Item $log -ErrorAction SilentlyContinue
        $tunnel = Start-Process -PassThru -NoNewWindow -FilePath $cloudflared `
            -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port" -RedirectStandardError $log
        $url = $null
        foreach ($i in 1..60) {
            Start-Sleep 1
            if (Test-Path $log) {
                $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
                if ($m) { $url = $m.Matches[0].Value; break }
            }
        }
        if (-not $url) { throw "the tunnel didn't give an address (see $log)" }
        Write-Host ""
        Write-Host "Wearlens is online at  $url" -ForegroundColor Green
        Write-Host "On a phone: open it, then 'Add to Home screen' (Android: Install app) to get the app."
        Write-Host "This address changes each time the tunnel starts. Ctrl+C stops the site."
        Wait-Process -Id $tunnel.Id
    }
} finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
    if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
}
