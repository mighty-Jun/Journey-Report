# HTTPS 터널: 이 PC에서 도는 서버(기본 8000번)를 Cloudflare 빠른 터널로 https 주소에 연결한다(B: 배포·HTTPS).
#   .\run\run_tunnel.ps1            → 화면에 https://○○○.trycloudflare.com 주소가 찍힌다
#   .\run\run_tunnel.ps1 -Port 8000
# 먼저 서버를 켠다(다른 창):
#   .\run\run_server.ps1 -Engine v1 -DataDir . -Storage postgres -Weather kma_asos -Auth firebase -RequireConsent
#
# - 계정·도메인 없이 되는 "빠른 터널"이라 **켤 때마다 주소가 바뀐다.** 바뀐 주소는 앱의 설정 > 서버 주소에 넣는다.
#   주소를 고정하려면 Cloudflare 계정과 도메인으로 이름 있는 터널을 만들어야 한다(미구성).
# - 서버가 인터넷에 공개된다. 반드시 -Auth firebase(로그인 필수)로 켠 서버에만 붙인다.
#   로그인 없이 열리는 것은 /v1/health, /v1/map(데이터 없는 지도 페이지), /docs뿐이다.
# - 이 PC가 꺼지거나 절전에 들어가면 서버도 터널도 멈춘다.
# - cloudflared.exe는 run\bin\에 둔다(저장소에 올리지 않음).
#   받는 곳: https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe
param([int]$Port = 8000, [int]$Retries = 6)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "run\bin\cloudflared.exe"
if (-not (Test-Path $exe)) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { $exe = $cmd.Source } else { throw "cloudflared가 없습니다. run\bin\cloudflared.exe로 받아 두세요(이 파일 맨 위 주소)." }
}
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/health" -TimeoutSec 5
} catch {
    throw "서버가 127.0.0.1:$Port 에서 응답하지 않습니다. 먼저 run_server.ps1로 서버를 켜세요."
}
if ($h.auth_mode -ne "firebase") {
    throw "서버가 로그인 없이(auth_mode=$($h.auth_mode)) 떠 있습니다. 인터넷에 공개하려면 -Auth firebase로 다시 켜세요."
}
Write-Host "서버 확인: engine=$($h.engine_version) auth=$($h.auth_mode) storage=$($h.storage)"
Write-Host "터널을 엽니다. 아래에 https://....trycloudflare.com 주소가 나옵니다. 종료: Ctrl+C"
# localhost 대신 127.0.0.1: IPv6(::1)을 먼저 시도해 느려지는 것을 피한다.
# 빠른 터널은 생성 요청이 간헐적으로 429(요청 과다)로 거절된다(12/2 확인). 바로 끝나면 잠시 뒤 다시 시도한다.
for ($try = 1; $try -le $Retries; $try++) {
    $started = Get-Date
    & $exe tunnel --no-autoupdate --url "http://127.0.0.1:$Port"
    if (((Get-Date) - $started).TotalSeconds -gt 60) { break }   # 한동안 돌다가 끝난 것은 사용자가 끈 것
    if ($try -lt $Retries) {
        Write-Host "터널을 열지 못했습니다($try/$Retries). 15초 뒤 다시 시도합니다."
        Start-Sleep -Seconds 15
    }
}
