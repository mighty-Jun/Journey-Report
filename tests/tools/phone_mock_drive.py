"""실기 시험용 가상 주행: 업로드 형식 궤적(JSON)을 USB로 연결한 Android 폰에 모의 위치로 흘려보낸다.

실제로 차를 몰지 않고 앱의 기록 → 업로드 → 리포트 흐름(화면 끔·앱 전환 중 기록 유지 포함)을 폰에서 시험한다.
궤적은 tests/tools/simulate_trip.py로 만든 시뮬레이션 파일을 쓴다(개인 위치 아님). 좌표는 화면에 출력하지 않는다.

  python tests/tools/phone_mock_drive.py setup       모의 위치 켜기(gps·network·fused 시험 제공자)
  python tests/tools/phone_mock_drive.py play <궤적.json> [--every 2] [--hz 1] [--lead 15] [--tail 60]
      궤적 재생. 처음 --lead초는 출발점에, 끝난 뒤 --tail초는 도착점에 머문다. lead 동안 앱에서 "주행 시작"을,
      tail 동안 "주행 종료"를 누른다(모의 위치가 멈추면 몇 초 안에 폰의 실제 위치가 다시 들어온다).
  python tests/tools/phone_mock_drive.py hold <궤적.json> [--index 0] [--seconds 30]   한 점에 머무르기
  python tests/tools/phone_mock_drive.py cleanup     모의 위치 끄기(**시험 뒤 반드시 실행**)

- adb가 PATH에 있어야 하고, 폰은 개발자 옵션의 USB 디버깅이 켜져 있어야 한다. 셸에 모의 위치 권한을 준다
  (appops set com.android.shell android:mock_location allow). cleanup이 제공자를 지우고 권한을 되돌린다.
- gps·network·fused 제공자를 함께 바꾼다. Google Play 서비스의 통합 위치(geolocator 기본)는 fused 시험 제공자가
  있어야 모의 위치를 받는다. gps·network만 바꾸면 앱에는 실제 위치가 들어간다(12/2 Galaxy S25 Ultra, Android 17에서 확인).
  다른 조합은 환경 변수로 지정한다(예: MOCK_PROVIDERS=gps,network).
- 위치는 한 번 넣으면 다음 값을 넣을 때까지 반복되지 않으므로 --hz(기본 1초에 1번)로 계속 넣는다.
- 모의 위치에는 속도·방향이 없어 앱의 기록 화면에는 0 km/h로 보인다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PROVIDERS = tuple(os.environ.get("MOCK_PROVIDERS", "gps,network,fused").split(","))
SHELL_PKG = "com.android.shell"


def adb(*args: str, check: bool = True) -> str:
    r = subprocess.run(["adb", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        sys.exit(f"adb {' '.join(args[:4])} … 실패: {r.stderr.strip() or r.stdout.strip()}")
    return (r.stdout + r.stderr).strip()


def setup() -> None:
    adb("shell", "appops", "set", SHELL_PKG, "android:mock_location", "allow")
    for p in PROVIDERS:
        adb("shell", "cmd", "location", "providers", "remove-test-provider", p, check=False)
        adb("shell", "cmd", "location", "providers", "add-test-provider", p, "--supportsSpeed", "--supportsBearing",
            "--supportsAltitude")
        adb("shell", "cmd", "location", "providers", "set-test-provider-enabled", p, "true")
    print("모의 위치 켬:", ", ".join(PROVIDERS))


def cleanup() -> None:
    for p in PROVIDERS:
        adb("shell", "cmd", "location", "providers", "remove-test-provider", p, check=False)
    adb("shell", "appops", "set", SHELL_PKG, "android:mock_location", "default", check=False)
    print("모의 위치 끔, 셸 권한 되돌림")


class Feeder:
    """adb shell을 하나 열어 두고 명령을 줄 단위로 보낸다(점마다 adb를 새로 띄우면 간격이 흔들린다)."""

    def __init__(self):
        self.p = subprocess.Popen(["adb", "shell"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, text=True)

    def send(self, lat: float, lon: float, acc: float) -> None:
        for prov in PROVIDERS:
            self.p.stdin.write(f"cmd location providers set-test-provider-location {prov} "
                               f"--location {lat:.7f},{lon:.7f} --accuracy {acc:.1f}\n")
        self.p.stdin.flush()

    def stay(self, p: dict, seconds: float, label: str = "") -> int:
        """한 점을 1초마다 다시 넣으며 머문다."""
        if seconds <= 0:
            return 0
        if label:
            print(f"{label} {seconds:.0f}초", flush=True)
        end, n = time.monotonic() + seconds, 0
        while time.monotonic() < end:
            self.send(p["lat"], p["lon"], p.get("acc") or 8.0)
            n += 1
            time.sleep(1.0)
        return n

    def close(self) -> None:
        try:
            self.p.stdin.write("exit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.p.kill()


def load_points(path: str) -> list[dict]:
    trip = json.loads(open(path, encoding="utf-8").read())
    return sorted(trip["points"], key=lambda p: p["t"])


def play(path: str, every: int, hz: float, lead: float, tail: float) -> None:
    pts = load_points(path)[::every]
    f = Feeder()
    try:
        f.stay(pts[0], lead, "출발점에 머무름(이 동안 '주행 시작'):")
        t0 = time.monotonic()
        print(f"재생 시작: {len(pts)}점, 약 {len(pts) / hz:.0f}초", flush=True)
        for i, p in enumerate(pts):
            delay = t0 + i / hz - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            f.send(p["lat"], p["lon"], p.get("acc") or 8.0)
            if (i + 1) % 30 == 0:
                print(f"  {i + 1}/{len(pts)}점  {time.monotonic() - t0:.0f}s", flush=True)
        print(f"재생 끝: {len(pts)}점, {time.monotonic() - t0:.0f}초", flush=True)
        f.stay(pts[-1], tail, "도착점에 머무름(이 동안 '주행 종료'):")
    finally:
        f.close()
    print("끝", flush=True)


def hold(path: str, index: int, seconds: float) -> None:
    f = Feeder()
    try:
        n = f.stay(load_points(path)[index], seconds)
    finally:
        f.close()
    print(f"고정 끝: {n}회")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("cleanup")
    pl = sub.add_parser("play")
    pl.add_argument("trip")
    pl.add_argument("--every", type=int, default=1, help="n번째 점만 사용(속도 n배)")
    pl.add_argument("--hz", type=float, default=1.0)
    pl.add_argument("--lead", type=float, default=15, help="재생 전 출발점에 머무는 시간(초)")
    pl.add_argument("--tail", type=float, default=60, help="재생 뒤 도착점에 머무는 시간(초)")
    ho = sub.add_parser("hold")
    ho.add_argument("trip")
    ho.add_argument("--index", type=int, default=0)
    ho.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
    elif a.cmd == "cleanup":
        cleanup()
    elif a.cmd == "play":
        play(a.trip, max(1, a.every), a.hz, a.lead, a.tail)
    else:
        hold(a.trip, a.index, a.seconds)


if __name__ == "__main__":
    main()
