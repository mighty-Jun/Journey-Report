# 서버

주행 궤적을 받아 엔진으로 분석하고 리포트를 저장하는 FastAPI 서버입니다.

## 실행

저장소 루트에서 실행합니다. 가짜 엔진은 데이터 없이 동작합니다.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r server/requirements.txt
uvicorn server.main:app --port 8000 --workers 1
```

- API 설명서: http://localhost:8000/docs
- 지도 화면: http://localhost:8000/v1/map?demo=1

엔진 v1은 전국 위험표와 학습된 모델이 있어야 합니다. `pip install -r engine/requirements-v0.txt`로 패키지를 설치하고 `ENGINE=v1`, `ENGINE_DATA_DIR`을 설정합니다. 메모리를 약 2GB 쓰므로 작업자는 1개만 띄웁니다.

설정 항목은 `config.py` 맨 위와 `.env.example`에 있습니다. 키와 비밀번호는 환경 변수나 `secrets/` 폴더에서 읽습니다. 이 폴더는 저장소에 올리지 않습니다.

## API

| 경로 | 내용 |
|---|---|
| `GET /v1/health` | 엔진 버전과 서버 상태 |
| `POST /v1/trips` | 궤적을 분석하고 리포트 저장 |
| `POST /v1/trips/gpx` | GPX 파일로 같은 작업 |
| `GET /v1/trips`, `GET·DELETE /v1/trips/{id}` | 주행 목록, 1건 조회, 삭제 |
| `POST /v1/trips/{id}/reanalyze` | 저장된 구간을 현재 엔진으로 다시 분석 |
| `POST /v1/preview` | 출발 전 경로 분석. 외부 경로 API 키가 거절되어 실제 호출은 확인하지 못함 |
| `POST /v1/me/consent`, `DELETE /v1/me` | 위치정보 동의, 계정과 기록 삭제 |
| `GET /v1/map` | 앱에서 여는 지도 화면 |

## 위치정보

원본 GPS 좌표는 분석할 때만 쓰고 버립니다. 저장소에는 좌표를 받는 메서드가 없고 로그에는 점 개수와 처리 시간만 남깁니다.
