"""Firebase 토큰 검증 실제 시험 (B).

서버를 AUTH_MODE=firebase로 켠 상태에서, Firebase 테스트 계정으로 로그인해 받은 ID 토큰으로 서버를 불러 본다.
비밀번호는 화면에 표시되지 않고(getpass), 토큰도 출력하지 않는다.

준비
  1. Firebase 콘솔 → Authentication → 로그인 방법에서 "이메일/비밀번호" 사용 설정
  2. Authentication → 사용자 → 사용자 추가 (테스트 계정)
  3. 웹 API 키: secrets\firebase_web_api_key.txt 에 두거나 환경 변수로  $env:FIREBASE_WEB_API_KEY = "..."
     (프로젝트 설정 → 일반 → "웹 API 키")
  4. 서버: .\run\run_server.ps1 -Engine v1 -DataDir . -Storage postgres -Auth firebase  (다른 창)
     가짜 엔진으로 볼 때는 .\run\run_server_firebase.ps1

실행
  python run\firebase_token_test.py                  # 서버 기본값 http://localhost:8000
  python run\firebase_token_test.py --server https://○○○.trycloudflare.com
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys

import httpx

from pathlib import Path

KEY_FILE = Path(__file__).resolve().parents[1] / "secrets" / "firebase_web_api_key.txt"
SIGN_IN = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'통과' if ok else '실패'}] {label}{(' — ' + detail) if detail else ''}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8000")
    args = ap.parse_args()
    base = args.server.rstrip("/")

    api_key = os.environ.get("FIREBASE_WEB_API_KEY", "").strip()
    if not api_key and KEY_FILE.exists():
        api_key = KEY_FILE.read_text(encoding="utf-8").strip()
    api_key = api_key or input("Firebase 웹 API 키: ").strip()
    email = input("테스트 계정 이메일: ").strip()
    password = getpass.getpass("테스트 계정 비밀번호(화면에 안 보임): ")

    print("\n1) Firebase 로그인")
    r = httpx.post(SIGN_IN, params={"key": api_key},
                   json={"email": email, "password": password, "returnSecureToken": True}, timeout=20)
    del password
    if r.status_code != 200:
        msg = r.json().get("error", {}).get("message", r.text[:200])
        print(f"  로그인 실패: {msg}")
        print("  (EMAIL_NOT_FOUND/INVALID_PASSWORD/INVALID_LOGIN_CREDENTIALS → 계정 확인, "
              "OPERATION_NOT_ALLOWED → 이메일/비밀번호 로그인 켜기, API key not valid → 웹 API 키 확인)")
        return 1
    token = r.json()["idToken"]
    print("  로그인 성공 (토큰은 출력하지 않음)")

    print(f"\n2) 서버 확인: {base}")
    h = httpx.get(f"{base}/v1/health", timeout=20).json()
    results = [check("서버가 firebase 모드", h.get("auth_mode") == "firebase", f"auth_mode={h.get('auth_mode')}")]

    r = httpx.get(f"{base}/v1/trips", timeout=20)
    results.append(check("토큰 없이 → 401", r.status_code == 401, str(r.status_code)))
    r = httpx.get(f"{base}/v1/trips", headers={"Authorization": "Bearer not-a-real-token"}, timeout=20)
    results.append(check("가짜 토큰 → 401", r.status_code == 401, str(r.status_code)))
    r = httpx.get(f"{base}/v1/trips", headers={"Authorization": f"Bearer {token}"}, timeout=20)
    results.append(check("진짜 토큰 → 200", r.status_code == 200,
                         f"{r.status_code}, 주행 {len(r.json().get('trips', []))}건" if r.status_code == 200 else str(r.status_code)))

    print("\n모든 확인 통과" if all(results) else "\n실패한 항목이 있어요")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
