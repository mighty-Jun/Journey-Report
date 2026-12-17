"""scripts/ml/risk_core.py의 상수 사본.

risk_core를 직접 import하지 않는 이유: import할 때 data/model_outputs·models 폴더를 만들고 pyogrio를 불러오는 등
부수 효과가 있어 서버 배포 환경에 맞지 않는다. 값이 어긋나지 않는지는 tests/test_engine_constants.py가
risk_core.py 원문을 읽어(실행하지 않고) 비교한다.
"""
TYPES = ["추돌", "측면충돌", "정면충돌", "차대차기타", "보행자_횡단중", "보행자_기타", "차량단독"]
CTX = ["hour", "dow", "month", "sido", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
ROAD_CLASS = {101: "고속국도", 102: "도시고속도로", 103: "일반국도", 104: "특별·광역시도", 105: "국가지원지방도", 106: "지방도", 107: "시군도"}
