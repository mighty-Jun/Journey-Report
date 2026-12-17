"""4단계: 엔진 데이터와 메모리 점검.

  python run\\check_data.py --data-dir D:\\journey_data              엔진 v0 기준(v1 파일은 있는지만 알려 줌)
  python run\\check_data.py --data-dir D:\\journey_data --engine v1  엔진 v1 기준(v1 파일이 없으면 실패)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED = ["data/model_outputs/link_base.npz", "data/model_outputs/meta.json", "data/model_outputs/m1_pred.npy",
            "data/model_outputs/link_feat_2022_25.pkl", "models/m1.joblib", "models/m2.joblib", "models/m3_fatal.joblib",
            "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", "data/raw/nodelink_2026-09-14/MOCT_LINK.dbf",
            "data/raw/nodelink_2026-09-14/MOCT_LINK.shx", "data/raw/nodelink_2026-09-14/MOCT_LINK.prj",
            "data/taas_accidents_link/accidents_2024.csv", "data/taas_accidents_link/accidents_2025.csv"]
# 엔진 v1이 더 읽는 파일 (engine/v1/engine.py REQUIRED와 맞춘다)
V1_REQUIRED = {"data/model_outputs/m2_sentence_rule.json": "사고 유형 문장 규칙(검증결과 19절)",
               "data/model_outputs/m3_sentence_rule.json": "사망 문장 기준(검증결과 26절)",
               "data/model_outputs/m4_sentence_rule.json": "조건 문장 확정 목록(검증결과 24절. 고속도로 안개는 엔진이 뺀다)",
               "data/model_outputs/ctx_defaults.json": "받지 못한 날씨 항목을 채우는 관측 중앙값 표"}
OPTIONAL = {"data/kma_stations.csv": "없으면 WEATHER=kma_asos(주행 시각 날씨 조회)를 켤 수 없습니다",
            "data/model_outputs/link_feat_m1_2024_25.pkl": "없으면 '위험 이유(M1 기여도)' 문장이 빠집니다",
            "data/model_outputs/ped_channel.npz": "없으면 '보행자 사고 주의' 구간이 빠집니다(엔진 v1.2, scripts/ml/build_ped_channel.py)",
            "data/model_outputs/m4_irr.csv": "없으면 '조건(비 오는 밤 등)' 문장이 빠집니다"}
NEED_RAM_GB = 16


def ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 2**30, psutil.virtual_memory().available / 2**30
    except ImportError:
        pass
    if sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--engine", default="v0", choices=["v0", "v1"])
    args = ap.parse_args()
    root = Path(args.data_dir)
    if not root.is_dir():
        sys.exit(f"✗ 데이터 루트가 없습니다: {root}")
    print(f"데이터 루트: {root.resolve()}\n\n[필수]")
    missing, total = 0, 0
    for p in REQUIRED:
        f = root / p
        if f.exists():
            total += f.stat().st_size
            print(f"  ✓ {p:<48} {f.stat().st_size / 2**20:9.1f} MB")
        else:
            missing += 1
            print(f"  ✗ {p:<48} 없음")
    print("\n[엔진 v1 추가]")
    v1_missing = 0
    for p, what in V1_REQUIRED.items():
        f = root / p
        if f.exists():
            total += f.stat().st_size
            print(f"  ✓ {p:<48} {f.stat().st_size / 2**20:9.1f} MB")
        else:
            v1_missing += 1
            print(f"  {'✗' if args.engine == 'v1' else '△'} {p:<48} 없음 — {what}")
    if args.engine == "v1":
        missing += v1_missing
    elif v1_missing:
        print("  → 위 파일이 없으면 ENGINE=v1로 띄울 수 없습니다(v0는 가능).")
    print("\n[선택]")
    for p, why in OPTIONAL.items():
        f = root / p
        if f.exists():
            total += f.stat().st_size
            print(f"  ✓ {p:<48} {f.stat().st_size / 2**20:9.1f} MB")
        else:
            print(f"  △ {p:<48} 없음 — {why}")
    print(f"\n합계 {total / 2**30:.2f} GB")

    tot, avail = ram_gb()
    if tot is not None:
        print(f"PC 메모리 {tot:.1f} GB (지금 사용 가능 {avail:.1f} GB)")
        if tot < NEED_RAM_GB:
            print(f"  ⚠ {NEED_RAM_GB}GB 미만입니다. 엔진 v0는 모델 담당 PC에서 실행하는 것이 안전합니다.")
    print()
    if missing:
        sys.exit(f"✗ 필수 파일 {missing}개가 없습니다. 모델 담당에게 받은 데이터를 위 구조로 놓으세요.")
    print(f"데이터 점검 통과. 다음: pytest tests\\test_engine_{args.engine}.py -s")


if __name__ == "__main__":
    main()
