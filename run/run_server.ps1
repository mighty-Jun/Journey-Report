# 3·5단계: 서버 실행
#   .\run\run_server.ps1                                     가짜 엔진
#   .\run\run_server.ps1 -Engine v0 -DataDir D:\journey_data 엔진 v0
# 로그는 화면과 run\logs\server.log에 함께 남습니다(run\check_log.py로 위치정보 점검).
# 작업자는 항상 1개입니다(엔진이 프로세스마다 메모리에 올라가기 때문).
#   .\run\run_server.ps1 -Engine v0 -DataDir D:\journey_data -Storage postgres
#                                                            엔진 v0 + PostgreSQL(재시작해도 주행이 남음, 재분석 시연용)
#   .\run\run_server.ps1 -Engine v1 -DataDir D:\journey_data -Storage postgres
#                                                            엔진 v1(데이터 묶음에 m2_sentence_rule.json·m4_sentence_rule.json·ctx_defaults.json 필요)
#   .\run\run_server.ps1 -Engine v1 -DataDir D:\journey_data -Storage postgres -Weather kma_asos
#                                                            주행 시각의 관측 날씨를 엔진에 넘김(server\weather.py).
#   -Weather kma_asos는 KMA_ASOS_KEY 환경 변수 또는 secrets\kma_authkey.txt(공공데이터포털 ASOS 시간자료 키)를 쓴다.
#   .\run\run_server.ps1 -Engine v1 -DataDir D:\journey_data -Storage postgres -Weather kma_asos -Auth firebase -RequireConsent
#                                                            시연 구성: Firebase 로그인 + 동의 기록이 없으면 업로드 거부.
#   -Auth firebase는 FIREBASE_CREDENTIALS 환경 변수 또는 secrets\firebase-service-account.json(서비스 계정 키)을 쓴다.
#   -Storage postgres는 DATABASE_URL 환경 변수 또는 secrets\local_db.env의 DATABASE_URL=... 줄을 쓴다(B 가이드와 같음).
param(
    [ValidateSet("fake", "v0", "v1")][string]$Engine = "fake",
    [string]$DataDir = "",
    [ValidateSet("", "memory", "postgres")][string]$Storage = "",
    [ValidateSet("", "off", "kma_asos")][string]$Weather = "",
    [ValidateSet("", "dev", "firebase")][string]$Auth = "",
    [switch]$RequireConsent,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "가상환경이 없습니다. 먼저 .\run\setup.ps1 을 실행하세요(2단계)." }

$env:ENGINE = $Engine
if ($Engine -ne "fake") {
    if (-not $DataDir) { $DataDir = $env:ENGINE_DATA_DIR }
    if (-not $DataDir) { throw "엔진 $Engine에는 -DataDir <데이터 루트>가 필요합니다(4단계)." }
    if (-not (Test-Path $DataDir)) { throw "데이터 루트가 없습니다: $DataDir" }
    $env:ENGINE_DATA_DIR = (Resolve-Path $DataDir).Path
}
if ($Auth) { $env:AUTH_MODE = $Auth }
if (-not $env:AUTH_MODE) { $env:AUTH_MODE = "dev" }
if ($env:AUTH_MODE -eq "firebase" -and -not $env:FIREBASE_CREDENTIALS -and -not $env:GOOGLE_APPLICATION_CREDENTIALS) {
    $fbKey = Join-Path $root "secrets\firebase-service-account.json"
    if (-not (Test-Path $fbKey)) { throw "AUTH_MODE=firebase에는 서비스 계정 키가 필요합니다(FIREBASE_CREDENTIALS 또는 secrets\firebase-service-account.json)." }
    $env:FIREBASE_CREDENTIALS = $fbKey
}
if ($RequireConsent) { $env:REQUIRE_CONSENT = "1" }
if ($Storage) { $env:STORAGE = $Storage }
if (-not $env:STORAGE) { $env:STORAGE = "memory" }
if ($env:STORAGE -eq "postgres" -and -not $env:DATABASE_URL) {
    $envFile = Join-Path $root "secrets\local_db.env"
    if (-not (Test-Path $envFile)) { throw "STORAGE=postgres에는 DATABASE_URL이 필요합니다(환경 변수 또는 secrets\local_db.env)." }
    $line = Get-Content $envFile | Where-Object { $_ -like 'DATABASE_URL=*' } | Select-Object -First 1
    if (-not $line) { throw "secrets\local_db.env에 DATABASE_URL=... 줄이 없습니다." }
    $env:DATABASE_URL = $line.Substring("DATABASE_URL=".Length).Trim()
}
if ($Weather) { $env:WEATHER = $Weather }
if (-not $env:WEATHER) { $env:WEATHER = "off" }
if ($env:WEATHER -eq "kma_asos" -and -not $env:KMA_ASOS_KEY -and -not $env:KMA_ASOS_KEY_FILE) {
    $keyFile = Join-Path $root "secrets\kma_authkey.txt"
    if (-not (Test-Path $keyFile)) { throw "WEATHER=kma_asos에는 KMA_ASOS_KEY가 필요합니다(환경 변수 또는 secrets\kma_authkey.txt)." }
    $env:KMA_ASOS_KEY_FILE = $keyFile
}

New-Item -ItemType Directory -Force (Join-Path $root "run\logs") | Out-Null
$env:JOURNEY_LOG_FILE = Join-Path $root "run\logs\server.log"

Write-Host "ENGINE=$($env:ENGINE)  AUTH_MODE=$($env:AUTH_MODE)  REQUIRE_CONSENT=$($env:REQUIRE_CONSENT)  STORAGE=$($env:STORAGE)  WEATHER=$($env:WEATHER)  PORT=$Port"
if ($Engine -ne "fake") { Write-Host "ENGINE_DATA_DIR=$($env:ENGINE_DATA_DIR)  (엔진 로드에 몇 분 걸릴 수 있습니다)" }
Write-Host "로그 파일: $($env:JOURNEY_LOG_FILE)   종료: Ctrl+C"
& $py -m uvicorn server.main:app --host 0.0.0.0 --port $Port --workers 1
