"""엔진 v1 문장 규칙 (무거운 라이브러리 없음, 데이터 없이 시험 가능).

- segments: 위험 링크를 구간으로 묶기 (v0와 같은 계산, v1 독립을 위해 사본)
- tiered_sections·count_badge·basis_phrase: 12/3 추가 (분위 단계별 선정과 쏠림 완화, 건수 배지, 조건 문구)
- M2 유형 문장: argmax 대신 '학습 기저율 대비 배수' 규칙 (data/model_outputs/m2_sentence_rule.json, 검증결과 19절)
- M3 사망 문장: 보정 구간에서 고정한 기준, 문장의 숫자는 검증 집단의 배수 (data/model_outputs/m3_sentence_rule.json, 검증결과 26절)
- M4 조건 문장: 확정 7개 목록에서 고속도로 안개를 뺀 6개 (data/model_outputs/m4_sentence_rule.json, 검증결과 24절)
"""
from __future__ import annotations

from engine.v1.context import COND_LABEL, COND_ORDER

TYPES = ["추돌", "측면충돌", "정면충돌", "차대차기타", "보행자_횡단중", "보행자_기타", "차량단독"]


def segments(flag, lengths, max_gap_m: float = 300.0) -> list[tuple[int, int]]:
    """경로 순서의 위험 표시(flag)를 구간으로 묶는다 (v0 rules.segments와 같은 계산)."""
    segs, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j, gap, k = i, 0, i + 1
            while k < n and gap <= max_gap_m:
                if flag[k]:
                    j, gap = k, 0
                else:
                    gap += lengths[k]
                k += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


# ============================================================ 주의 구간 고르기 (12/3: 분위 단계별 선정, 쏠림 완화)
def sections_wanted(route_km: float) -> int:
    """경로 길이에 따라 보여 줄 주의 구간 수(사고 이력이 있는 구간 기준). 긴 경로일수록 조금 더 보여 준다."""
    return 3 if route_km < 50 else 4 if route_km < 150 else 5


def min_separation_m(route_km: float) -> float:
    """보여 주는 구간 사이의 최소 간격: 경로 길이의 2%(500m~5km). 이보다 가까운 구간은 '근처에 n곳 더'로 묶는다."""
    return float(min(max(route_km * 1000 * 0.02, 500.0), 5000.0))


def tiered_sections(flags_by_tier, lengths, want: int, min_sep_m: float, score) -> list[dict]:
    """엄격한 분위부터 구간을 잡고, 모자랄 때만 다음 분위에서 '아직 안 잡힌 곳'의 구간을 보탠다.

    이전 규칙(12/3 이전)은 3곳이 안 되면 분위 전체를 낮춰 다시 묶었다. 그러면 ① 상위 1% 구간이 주변의 덜 위험한
    링크와 합쳐져 넓어지고 ② 모든 구간의 문구가 "상위 10%"로 내려갔다. 여기서는 구간마다 자기가 잡힌 분위를 가진다.

    flags_by_tier: 엄격한 순서의 위험 표시 배열 목록(같은 길이). score(i, j): 정렬용 값(구간의 M1 합).
    같은 분위 안에서는 score가 큰 순. 이미 보여 주기로 한 구간에서 min_sep_m 안에 있는 구간은 따로 보여 주지 않고
    그 구간의 near를 1 올린다(한 동네에 몰린 구간이 목록을 다 차지하지 않게).
    반환: [{"i", "j", "tier", "near"}] 우선순위순.
    """
    cum = [0.0]
    for x in lengths:
        cum.append(cum[-1] + float(x))
    kept, taken = [], []
    for tier, flag in enumerate(flags_by_tier):
        new = [(i, j) for (i, j) in segments(flag, lengths) if not any(i <= b and a <= j for a, b in taken)]
        new.sort(key=lambda s: -score(*s))
        for (i, j) in new:
            taken.append((i, j))
            host = next((k for k in kept if max(cum[i] - cum[k["j"] + 1], cum[k["i"]] - cum[j + 1]) < min_sep_m), None)
            if host is not None:
                host["near"] += 1
            else:
                kept.append({"i": i, "j": j, "tier": tier, "near": 0})
        if len(kept) >= want:
            break
    return kept


# ============================================================ 보행자 사고 주의 구간 (12/3: 곱 채널, 검증결과 25·27절)
PED_MAX_SECTIONS = 2             # M1 목록에 보태는 보행자 구간 수 상한
PED_EXCLUDED_RANKS = (101, 102)  # 고속국도·도시고속: 보행자 사고가 연 159건·201건(2025)뿐이라 그 안의 분위는 근거가 얇다


def blocked_near(lengths, shown, min_sep_m: float) -> list[bool]:
    """이미 보여 주는 구간(shown: [(i, j)]) 안이거나 그 앞뒤 min_sep_m 안에 있는 링크를 True로 표시한다."""
    cum = [0.0]
    for x in lengths:
        cum.append(cum[-1] + float(x))
    return [any(max(cum[k] - cum[j + 1], cum[i] - cum[k + 1]) < min_sep_m for i, j in shown) for k in range(len(lengths))]


def pedestrian_sections(flags_by_tier, lengths, shown, min_sep_m: float, score, want: int = PED_MAX_SECTIONS) -> list[dict]:
    """M1이 고른 구간(shown)과 그 근처를 뺀 곳에서 보행자 사고 위험(M1×M2 곱)이 높은 구간을 want곳까지 고른다.

    flags_by_tier: 곱의 도로유형 내 분위 기준을 넘는 링크 표시(엄격한 순서, 고속국도·도시고속은 호출하는 쪽이 뺀다).
    고르는 방식은 tiered_sections와 같다(엄격한 분위 먼저, 가까운 구간은 하나로). 반환 형식도 같다.
    근거: 경로당 상위 5개를 곱으로 고르면 M1 단독보다 보행자 사고를 더 포착(25절), M1 목록에 보태는 링크만 따로 재도
    M1의 다음 순위보다 보행자 사고가 많다(27절)."""
    blocked = blocked_near(lengths, shown, min_sep_m)
    flags = [[bool(f) and not b for f, b in zip(flag, blocked)] for flag in flags_by_tier]
    return tiered_sections(flags, lengths, want, min_sep_m, score)[:want]


def pedestrian_sentences(pct: int, ped_count: int, all_count: int, near: int, near_txt: str) -> list[dict]:
    """보행자 구간의 문장. 구간별 예측값(건수·확률)은 적지 않는다: 유형별 값은 수준이 어긋나고(20.1절) 순위만 검증됐다."""
    sent = [{"kind": "risk", "text": f"같은 도로 유형 중 km당 보행자 사고 위험이 상위 {pct}% 안에 드는 구간이에요."},
            {"kind": "info", "text": f"최근 4년(2022~2025) 이 구간에서 기록된 보행자 사고는 {ped_count}건이에요(전체 사고 {all_count}건)."}]
    if near:
        sent.append({"kind": "info", "text": f"이 구간 앞뒤 약 {near_txt} 안에 보행자 사고 위험이 비슷하게 높은 구간이 {near}곳 더 있어요."})
    sent.append({"kind": "reason", "text": "사고가 얼마나 나는지와, 사고가 났을 때 보행자 사고일 가능성을 함께 따져 고른 구간이에요. "
                                           "전체 사고 위험 순위만으로는 위 목록에 들지 않았어요."})
    return sent


# 구간의 '사고 건수' 배지. 문장에 찍히는 건수와 어긋나지 않게 건수로만 정한다(12/3: "드러나지 않음" + "13건" 모순 수정).
HOTSPOT_MIN = 3        # 한 링크에 최근 4년 3건 이상이면 사고가 잦은 지점
HIDDEN_MAX_TOTAL = 2   # 구간 전체가 최근 4년 2건 이하일 때만 '사고 건수로는 드러나지 않음'


def count_badge(link_counts) -> str | None:
    """'frequent'(3건 이상인 링크가 있음) / 'hidden'(구간 합계 2건 이하) / None(그 사이: 배지 없음)."""
    counts = [float(c) for c in link_counts]
    if not counts:
        return None
    if max(counts) >= HOTSPOT_MIN:
        return "frequent"
    return "hidden" if sum(counts) <= HIDDEN_MAX_TOTAL else None


def basis_phrase(time_source: str, has_weather: bool) -> str:
    """유형·심각도 문장 앞에 붙이는 '어떤 조건으로 계산했나'. M2·M3는 구간 특징과 함께 시각·날씨도 입력으로 쓰므로,
    문장이 구간만의 성질처럼 읽히지 않게 한다(12/3). 시각을 모를 때(기본 시나리오)는 notices에만 적는다."""
    if time_source == "default":
        return ""
    return "이번 주행 시각·날씨 기준으로, " if has_weather else "이번 주행 시각 기준으로, "


# ============================================================ M2 사고 유형 문장
# 문장 후보. 보행자는 '보행자(통합)' 하나로만 낸다(횡단중·기타를 따로 내면 같은 구간에 보행자 문장이 겹친다).
# 측면충돌·차대차기타는 manifest에서 selected_m이 null(어떤 배수로도 기준 미달)이라 후보가 아니다.
TYPE_CANDIDATES = {"보행자(통합)": ("보행자_횡단중", "보행자_기타"), "차량단독": ("차량단독",),
                   "추돌": ("추돌",), "정면충돌": ("정면충돌",)}
TYPE_TXT = {"보행자(통합)": "보행자 사고", "차량단독": "차량 단독 사고", "추돌": "추돌 사고", "정면충돌": "정면 충돌 사고"}
MAX_TYPE_SENTENCES = 2


def load_type_rule(manifest: dict) -> dict:
    """manifest → {후보: (m, 학습 기저율, test 향상 배수)}. selected_m이 null인 후보는 뺀다."""
    out = {}
    for name in TYPE_CANDIDATES:
        m = manifest["selected_m"].get(name)
        if m is None:
            continue
        out[name] = (float(m), float(manifest["base_train"][name]), float(manifest["test_result"][name]["lift"]))
    if not out:
        raise ValueError("m2_sentence_rule.json에 쓸 수 있는 유형이 없습니다")
    return out


def type_probs(p7) -> dict:
    """7유형 확률 벡터(TYPES 순) → 후보 이름별 확률."""
    return {name: float(sum(p7[TYPES.index(t)] for t in members)) for name, members in TYPE_CANDIDATES.items()}


def select_types(p7, rule: dict, max_n: int = MAX_TYPE_SENTENCES) -> list[tuple[str, float]]:
    """p_t >= m_t × 학습 기저율인 후보를 기저율 대비 배수가 큰 순으로 최대 max_n개. 반환: [(이름, 배수)]."""
    p = type_probs(p7)
    hits = [(name, p[name] / base) for name, (m, base, _) in rule.items() if p[name] >= m * base]
    return sorted(hits, key=lambda x: -x[1])[:max_n]


def _half(x: float) -> str:
    """0.5 단위 반올림 표기: 2.15 → '2', 2.64 → '2.5'."""
    return f"{round(x * 2) / 2:g}"


def type_sentence(name: str, rule: dict, basis: str = "") -> str:
    """구간 문장. 숫자는 구간별 확률이 아니라 검증(test 2024~25)에서 이 규칙으로 고른 사고들의 향상 배수다.
    basis: basis_phrase()가 만든 조건 문구(없으면 빈 문자열)."""
    lift = rule[name][2]
    return (f"{basis}사고가 난다면 {TYPE_TXT[name]}일 가능성이 평균보다 높은 구간이에요"
            f"(검증에서 이렇게 고른 구간은 평균의 약 {_half(lift)}배).")


# ============================================================ M3 사망 문장 (12/3: 사전 등록 기준, 검증결과 26절)
def load_severity_rule(manifest: dict) -> dict | None:
    """manifest(m3_sentence_rule.json) → {"m", "base", "lift", "show_number"}. 기준을 만족한 m이 없으면 None(문장 없음).

    base는 엔진이 쓰는 배포 모델의 학습 기간 사망 비율(manifest의 deployed_model_check.base. 같은 m을 배포 모델에
    적용한 결과가 거기 있다). 없으면 3분할 모델의 학습 비율. lift는 문장에 적는 숫자(test 향상 배수)."""
    m = manifest.get("selected_m")
    if m is None:
        return None
    dep = manifest.get("deployed_model_check") or {}
    return {"m": float(m), "base": float(dep.get("base", manifest["base_train"])),
            "lift": float(manifest["test_result"]["lift"]), "show_number": bool(manifest.get("show_number"))}


def severity_hit(p_fatal: float, rule: dict | None) -> bool:
    """사망 문장을 낼지: p_fatal >= m × base (보정 구간에서 고정한 m)."""
    return rule is not None and p_fatal >= rule["m"] * rule["base"]


def severity_sentence(rule: dict, basis: str = "") -> str:
    """사망 문장. 숫자는 구간별 값이 아니라 검증(test 2024~25)에서 이 기준에 든 사고들의 사망 비율 배수다(M2 문장과 같은
    방식). 사망 사고는 드물어 구간별 값은 구간 단위로 확인할 수 없다. 비교 대상은 모든 시각·날씨를 합친 전국 평균이다.
    밤·비처럼 조건이 나쁘면 어느 구간이든 기준을 넘기 쉬우므로, 조건을 넣어 계산했을 때는 그 사실을 문장에 적는다."""
    base = "전국 평균(모든 시간대·날씨)" if basis else "전국 평균"
    tail = f"(검증에서 이 기준에 든 사고의 사망 비율은 평균의 약 {_half(rule['lift'])}배)" if rule["show_number"] else ""
    return f"{basis}사고가 나면 사망 사고로 이어질 위험이 {base}보다 높은 구간이에요{tail}."


# ============================================================ M4 조건 문장
ROAD_GROUP = {101: "고속·도시고속(101,102)", 102: "고속·도시고속(101,102)", 103: "일반국도(103)",
              104: "특별·광역시도(104)", 105: "지방도(105,106)", 106: "지방도(105,106)", 107: "시군도(107)"}
GROUP_LABEL = {"고속·도시고속(101,102)": "고속도로", "일반국도(103)": "일반국도", "특별·광역시도(104)": "특별·광역시도",
               "지방도(105,106)": "지방도", "시군도(107)": "시군도"}
COND_KEY = {"강수 x 야간(20~05시)": "rain_night", "강한 비(5mm/h 이상)": "heavy_rain", "안개(시정 1km 미만)": "fog"}
# 확정 목록(24절)에 있지만 서비스 문장으로는 쓰지 않는 항목(12/3 결정). 고속도로 안개는 6년 해당 사고 313건,
# test 배수 1.09, 운영 하한 1.10으로 일곱 개 중 근거가 가장 얇다. manifest(실험 기록)는 그대로 두고 여기서 뺀다.
COND_EXCLUDED = {("고속·도시고속(101,102)", "fog")}


def load_condition_rule(manifest: dict) -> dict:
    """manifest → {도로그룹: {조건 키: 운영 IRR}}. 모르는 조건 이름이 있으면 오류(문구를 만들 수 없음).
    COND_EXCLUDED 항목은 뺀다."""
    out: dict = {}
    for s in manifest["sentences"]:
        key = COND_KEY.get(s["조건"])
        if key is None:
            raise ValueError(f"m4_sentence_rule.json의 조건 '{s['조건']}'에 대한 문구가 없습니다")
        if s["도로그룹"] not in GROUP_LABEL:
            raise ValueError(f"m4_sentence_rule.json의 도로그룹 '{s['도로그룹']}'을 모릅니다")
        if (s["도로그룹"], key) in COND_EXCLUDED:
            continue
        out.setdefault(s["도로그룹"], {})[key] = float(s["운영_IRR"])
    return out


def condition_sentence(key: str, irr: float, group: str, now: bool) -> str:
    """M4는 도로 유형 단위 분석이므로 '이 도로 유형' 어법을 쓴다(지적사항 재검토 2절).
    강한 비는 강수 위에 곱해지는 추가 효과라 '약한 비보다'로 쓴다(11/1 점검 ②). 안개 문장은 없다(COND_EXCLUDED)."""
    gl = GROUP_LABEL[group]
    lead = "이번처럼 " if now else ""
    if key == "rain_night":
        return f"{lead}비나 눈이 오는 밤(20~05시)에는 이 도로 유형({gl})에서 사고가 비가 오지 않을 때보다 약 {irr:.1f}배 많이 나요."
    if key == "heavy_rain":
        return f"{lead}시간당 5mm 넘게 강한 비가 오면 이 도로 유형({gl})에서 사고가 약한 비보다 약 {irr:.1f}배 더 많이 나요."
    raise ValueError(key)


def condition_sentences(rank_code: int, cond_rule: dict, active: tuple, shown_groups: set) -> tuple[list[dict], list[str]]:
    """한 구간의 조건 문장과 켜진 조건 라벨.

    - 이번 주행 조건(active)이 이 도로 유형의 확정 조건에 해당하면: 라벨(배지·헤드라인용)은 구간마다 돌려주고,
      '이번처럼' 문장은 도로 유형당 첫 구간에만 낸다(같은 문장이 구간마다 반복되지 않게, 11/29 지적).
    - 아니면: 이 도로 유형의 대표 조건 문장(야간 강수 우선)을 리포트 전체에서 도로 유형당 한 번만 낸다.
      shown_groups는 호출하는 쪽이 구간 순서대로 넘기는 집합이고, 이 함수가 갱신한다.
    """
    group = ROAD_GROUP.get(int(rank_code))
    rules = cond_rule.get(group, {}) if group else {}
    if not rules:
        return [], []
    now = [k for k in COND_ORDER if k in active and k in rules]
    if now:
        labels = [COND_LABEL[k] for k in now]
        if group in shown_groups:
            return [], labels
        shown_groups.add(group)
        return [{"kind": "condition", "text": condition_sentence(k, rules[k], group, True)} for k in now], labels
    if group in shown_groups:
        return [], []
    shown_groups.add(group)
    k = next(k for k in COND_ORDER if k in rules)
    return [{"kind": "condition", "text": condition_sentence(k, rules[k], group, False)}], []
