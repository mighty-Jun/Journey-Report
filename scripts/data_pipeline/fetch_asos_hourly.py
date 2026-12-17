"""96개 ASOS 관측지점 x 2020~2025년 시간자료를 받아 data/asos_hourly/{stn_id}_{year}.csv로 저장한다.

- API 페이지당 최대 999건(직접 확인: 1000 요청 시 에러)까지만 허용되어, 1개 지점의 1년치
  (최대 8784시간)를 받으려면 페이지네이션이 필요하다.
- 이미 받은 지점-연도 파일은 건너뛰어 재실행 시 이어받기가 가능하다.
- data.go.kr 일 호출 한도(10,000건/서비스)를 고려해 호출 사이 짧은 대기시간을 둔다.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
KEY = (ROOT / "secrets" / "kma_authkey.txt").read_text().strip()
STN_PATH = ROOT / "data" / "kma_stations.csv"
OUT_DIR = ROOT / "data" / "asos_hourly"
OUT_DIR.mkdir(exist_ok=True)

URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
YEARS = range(2020, 2026)
PAGE_SIZE = 999
SLEEP_SEC = 0.3
MAX_WORKERS = 8
print_lock = Lock()

SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=MAX_WORKERS))

COLUMNS = ["tm", "stnId", "ta", "rn", "ws", "wd", "hm", "pa", "ps", "ts", "dsnw", "vs"]


def fetch_station_year(stn_id: int, year: int) -> pd.DataFrame:
    rows = []
    page = 1
    while True:
        params = {
            "serviceKey": KEY,
            "pageNo": str(page),
            "numOfRows": str(PAGE_SIZE),
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "HR",
            "startDt": f"{year}0101",
            "startHh": "00",
            "endDt": f"{year}1231",
            "endHh": "23",
            "stnIds": str(stn_id),
        }
        for attempt in range(3):
            try:
                r = SESSION.get(URL, params=params, timeout=30)
                d = r.json()
                break
            except (requests.exceptions.RequestException, ValueError) as e:
                if attempt == 2:
                    raise
                print(f"    재시도 {attempt+1}/3 ({stn_id},{year},p{page}): {e}", file=sys.stderr)
                time.sleep(2)

        header = d["response"]["header"]
        if header["resultCode"] != "00":
            raise RuntimeError(f"API 오류 stn={stn_id} year={year} page={page}: {header}")

        body = d["response"]["body"]
        total = body["totalCount"]
        if total == 0:
            return pd.DataFrame(columns=COLUMNS)

        items = body["items"]["item"]
        if isinstance(items, dict):
            items = [items]
        rows.extend(items)

        if page * PAGE_SIZE >= total:
            break
        page += 1
        time.sleep(SLEEP_SEC)

    df = pd.DataFrame(rows)
    return df[[c for c in COLUMNS if c in df.columns]]


def run_task(stn_id: int, year: int, idx: int, total: int) -> None:
    out_path = OUT_DIR / f"{stn_id}_{year}.csv"
    if out_path.exists():
        return
    try:
        df = fetch_station_year(stn_id, year)
    except Exception as e:
        with print_lock:
            print(f"[{idx}/{total}] 지점{stn_id} {year}년 실패: {e}", file=sys.stderr)
        return
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    with print_lock:
        print(f"[{idx}/{total}] 지점{stn_id} {year}년 {len(df)}건 저장", flush=True)


def main() -> None:
    stn = pd.read_csv(STN_PATH)
    stn_ids = stn["stn_id"].tolist()

    tasks = [(stn_id, year) for stn_id in stn_ids for year in YEARS]
    total = len(tasks)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [
            pool.submit(run_task, stn_id, year, idx, total)
            for idx, (stn_id, year) in enumerate(tasks, start=1)
        ]
        for f in as_completed(futures):
            f.result()


if __name__ == "__main__":
    main()
