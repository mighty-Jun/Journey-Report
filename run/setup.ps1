# 2단계: 파이썬 가상환경 만들기와 패키지 설치
#   .\run\setup.ps1               서버만 (가짜 엔진으로 개발)
#   .\run\setup.ps1 -WithEngine   서버 + 엔진 v0 (버전 고정 패키지)
param([switch]$WithEngine)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "실패: $exe $($argv -join ' ')" }
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "== 가상환경(.venv) 만들기 (Python 3.14)"
    & py -3.14 -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        if ($WithEngine) { throw "Python 3.14를 찾지 못했습니다. 엔진 v0는 3.14가 필요합니다(1단계)." }
        Write-Warning "Python 3.14가 없어 기본 Python 3으로 만듭니다(가짜 엔진 시험만 가능)."
        Run "py" @("-3", "-m", "venv", ".venv")
    }
} else {
    Write-Host "== 기존 가상환경(.venv) 사용"
}
$py = Join-Path $root ".venv\Scripts\python.exe"
$ver = (& $py -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
Write-Host "== 가상환경 Python $ver"
if ($WithEngine -and $ver -ne "3.14") {
    throw ("가상환경이 Python $ver 입니다. 엔진 v0는 3.14가 필요합니다. " +
           "Python 3.14를 설치한 뒤 'Remove-Item -Recurse -Force .venv' 로 지우고 .\run\setup.ps1 -WithEngine 을 다시 실행하세요.")
}

Write-Host "== pip 업그레이드"
Run $py @("-m", "pip", "install", "--upgrade", "pip")
Write-Host "== 서버 패키지 설치 (server\requirements.txt)"
Run $py @("-m", "pip", "install", "-r", "server\requirements.txt")
if ($WithEngine) {
    Write-Host "== 엔진 v0 패키지 설치 (engine\requirements-v0.txt)"
    Run $py @("-m", "pip", "install", "-r", "engine\requirements-v0.txt")
}

Write-Host "== 설치 확인"
& $py run\check_install.py
Write-Host ""
Write-Host "다음: 새 창마다 .\.venv\Scripts\Activate.ps1 을 실행한 뒤 3단계(pytest)로 갑니다."
