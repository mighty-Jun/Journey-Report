"""기상청 API허브 지상관측 지점정보(SFC)를 받아 data/kma_stations.csv로 저장한다.

지점 목록은 거의 바뀌지 않는 정적 메타데이터이므로, 이 스크립트는 필요할 때
한 번만 실행하면 된다(매번 API를 호출할 필요 없음).
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
AUTH_KEY = (ROOT / "secrets" / "kma_apihub_authkey.txt").read_text().strip()
OUT_PATH = ROOT / "data" / "kma_stations.csv"

URL = "https://apihub.kma.go.kr/api/typ01/url/stn_inf.php"


def fetch_stations(tm: str = "202211300900") -> pd.DataFrame:
    r = requests.get(
        URL,
        params={"inf": "SFC", "stn": "", "tm": tm, "help": "1", "authKey": AUTH_KEY},
        timeout=40,
    )
    r.raise_for_status()
    text = r.content.decode("cp949")

    lines = [
        line for line in text.splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("=")
        and not line.strip().startswith("7777END")
    ]

    # law_addr(마지막 컬럼)에 공백이 포함되어 있어 고정 개수로 split해야 한다.
    cols = ["stn_id", "lon", "lat", "stn_sp", "ht", "ht_pa", "ht_ta", "ht_wd", "ht_rn",
            "stn_ad", "stn_ko", "stn_en", "fct_id", "law_id", "basin", "law_addr"]
    rows = [line.split(maxsplit=len(cols) - 1) for line in lines]
    df = pd.DataFrame(rows, columns=cols)
    df["lon"] = df["lon"].astype(float)
    df["lat"] = df["lat"].astype(float)
    return df[["stn_id", "stn_ko", "stn_en", "lon", "lat"]]


def main() -> None:
    df = fetch_stations()
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"관측지점 {len(df)}개 저장 완료 -> {OUT_PATH}")


if __name__ == "__main__":
    main()
