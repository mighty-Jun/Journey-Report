# B: Firebase 로그인 + PostgreSQL로 서버 실행 (가짜 엔진)
#   .\run\run_server_firebase.ps1
#   .\run\run_server_firebase.ps1 -Storage memory     DB 없이 토큰 검증만 볼 때
# 필요: secrets\firebase-service-account.json (Firebase 콘솔 → 프로젝트 설정 → 서비스 계정 → 새 비공개 키)
#       secrets\local_db.env 의 DATABASE_URL (Storage=postgres일 때)
# secrets\ 는 git에서 제외되어 있다. 키 파일을 저장소에 올리지 말 것(분담계획서 7.2).
param(
    [ValidateSet("postgres", "memory")][string]$Storage = "postgres",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$key = Join-Path $root "secrets\firebase-service-account.json"
if (-not (Test-Path $key)) { throw "서비스 계정 키가 없습니다: $key" }
$env:AUTH_MODE = "firebase"
$env:FIREBASE_CREDENTIALS = $key

$env:STORAGE = $Storage
if ($Storage -eq "postgres") {
    $envFile = Join-Path $root "secrets\local_db.env"
    if (-not $env:DATABASE_URL) {
        if (-not (Test-Path $envFile)) { throw "DATABASE_URL이 없습니다. secrets\local_db.env 또는 환경 변수로 지정하세요." }
        $line = Get-Content $envFile | Where-Object { $_ -like 'DATABASE_URL=*' } | Select-Object -First 1
        $env:DATABASE_URL = $line.Substring("DATABASE_URL=".Length)
    }
}
& (Join-Path $PSScriptRoot "run_server.ps1") -Port $Port
