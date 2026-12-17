"""엔진 v1 규칙·context 시험 (데이터·무거운 라이브러리 없이 돈다)."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from engine.v1.context import build_scenario, scenario_notice
from engine.v1.rules import (TYPES, condition_sentence, condition_sentences, load_condition_rule, load_type_rule,
                             select_types, type_probs, type_sentence)

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))

# ctx_defaults.json 형식의 작은 표: 모든 칸 같은 값(시험에서는 어느 칸을 골랐는지만 본다)
DEFAULTS = {f"{m}-{h}-{w}": {"ta": 10.0 + w, "ts": 11.0, "hm": 70.0 + 20 * w, "ws": 1.0, "vs": 2000.0 - 1000 * w}
            for m in range(1, 13) for h in range(24) for w in (0, 1)}

M2_MANIFEST = {
    "base_train": {"추돌": 0.159, "측면충돌": 0.347, "정면충돌": 0.038, "차대차기타": 0.237,
                   "보행자_횡단중": 0.064, "보행자_기타": 0.114, "차량단독": 0.040, "보행자(통합)": 0.178},
    "selected_m": {"추돌": 1.5, "측면충돌": None, "정면충돌": 1.25, "차대차기타": None,
                   "보행자_횡단중": 1.5, "보행자_기타": 1.25, "차량단독": 1.25, "보행자(통합)": 1.5},
    "test_result": {"추돌": {"lift": 1.999}, "정면충돌": {"lift": 2.07}, "보행자_횡단중": {"lift": 2.2},
                    "보행자_기타": {"lift": 2.12}, "차량단독": {"lift": 2.64}, "보행자(통합)": {"lift": 2.15}},
}
M4_MANIFEST = {"sentences": [
    {"도로그룹": "고속·도시고속(101,102)", "조건": "강수 x 야간(20~05시)", "운영_IRR": 1.412},
    {"도로그룹": "고속·도시고속(101,102)", "조건": "강한 비(5mm/h 이상)", "운영_IRR": 1.253},
    {"도로그룹": "고속·도시고속(101,102)", "조건": "안개(시정 1km 미만)", "운영_IRR": 1.236},
    {"도로그룹": "시군도(107)", "조건": "강수 x 야간(20~05시)", "운영_IRR": 1.397},
]}


def p7(**kw):
    """유형 확률 벡터(TYPES 순). 지정 안 한 유형은 나머지를 측면충돌에 몰아준다."""
    v = [kw.get(t, 0.0) for t in TYPES]
    v[TYPES.index("측면충돌")] += 1 - sum(v)
    return v


# ------------------------------------------------------------------ context
def test_default_scenario_without_time_or_weather():
    s = build_scenario(None, None, None, DEFAULTS)
    assert s.time_source == "default" and s.when is None
    assert (s.ctx["hour"], s.ctx["dow"], s.ctx["month"]) == (8, 1, 10)   # v0 SC0와 같은 시각
    assert s.ctx["rn"] == 0 and s.ctx["ta"] == 10.0 and s.active == ()
    assert "평일 아침 8시" in scenario_notice(s)


def test_trip_midpoint_time_in_kst():
    st = datetime(2026, 12, 3, 12, 30, tzinfo=timezone.utc)   # 21:30 KST
    s = build_scenario(st, st + timedelta(hours=1), None, DEFAULTS)
    assert s.time_source == "trip" and s.ctx["hour"] == 22 and s.ctx["month"] == 12 and s.ctx["dow"] == 3
    assert s.active == ()   # 날씨를 모르면 조건 문장을 켜지 않는다
    assert "목요일 22시" in scenario_notice(s) and "날씨 정보가 없어" in scenario_notice(s)


def test_naive_time_is_kst_and_context_time_wins():
    st = datetime(2026, 7, 1, 9, 0)
    s = build_scenario(st, None, {"time": "2026-07-01T23:00:00+09:00"}, DEFAULTS)
    assert s.time_source == "context" and s.ctx["hour"] == 23
    assert build_scenario(st, None, None, DEFAULTS).ctx["hour"] == 9


def test_rain_night_activates_and_fills_wet_defaults():
    s = build_scenario(datetime(2026, 12, 3, 22, 0, tzinfo=KST), None, {"weather": {"rain_mm": 2.0}}, DEFAULTS)
    assert s.active == ("rain_night",)
    assert s.ctx["rn"] == 2.0 and s.ctx["hm"] == 90.0 and s.ctx["vs"] == 1000.0   # wet=1 칸
    assert "강수 2mm/h" in scenario_notice(s)


def test_heavy_rain_and_fog_by_day():
    s = build_scenario(datetime(2026, 8, 1, 14, 0, tzinfo=KST), None,
                       {"weather": {"rain_mm": 7.0, "visibility_m": 800}}, DEFAULTS)
    assert s.active == ("heavy_rain", "fog")   # 낮이라 야간 강수는 아님
    assert s.ctx["vs"] == 80.0                  # m → ASOS 10m 단위


def test_bad_weather_values_are_dropped():
    s = build_scenario(None, None, {"weather": {"rain_mm": -1, "visibility_m": "foggy", "temp_c": True,
                                                "humidity": float("nan")}, "time": "not-a-time"}, DEFAULTS)
    assert s.weather == {} and s.time_source == "default" and s.active == ()
    assert build_scenario(None, None, "garbage", DEFAULTS).time_source == "default"


def test_dry_known_weather_does_not_activate():
    s = build_scenario(datetime(2026, 12, 3, 23, 0, tzinfo=KST), None, {"weather": {"rain_mm": 0}}, DEFAULTS)
    assert s.active == () and "비 없음" in scenario_notice(s)


# ------------------------------------------------------------------ M2 유형 문장
def test_type_rule_drops_null_types():
    rule = load_type_rule(M2_MANIFEST)
    assert set(rule) == {"보행자(통합)", "차량단독", "추돌", "정면충돌"}   # 측면충돌·차대차기타 없음


def test_select_types_threshold_and_order():
    rule = load_type_rule(M2_MANIFEST)
    # 기저율 그대로면 아무 문장도 없다(argmax였다면 측면충돌 문장이 나왔을 것)
    assert select_types(p7(**{t: M2_MANIFEST["base_train"][t] for t in TYPES if t != "측면충돌"}), rule) == []
    # 보행자 합 0.30 (0.30/0.178=1.69 ≥ 1.5), 차량단독 0.10 (2.5배) → 차량단독이 먼저
    got = select_types(p7(보행자_횡단중=0.15, 보행자_기타=0.15, 차량단독=0.10), rule)
    assert [n for n, _ in got] == ["차량단독", "보행자(통합)"]
    # 최대 2개
    many = select_types(p7(보행자_횡단중=0.2, 보행자_기타=0.2, 차량단독=0.1, 정면충돌=0.1, 추돌=0.3), rule)
    assert len(many) == 2


def test_type_probs_pedestrian_sum():
    assert type_probs(p7(보행자_횡단중=0.1, 보행자_기타=0.2))["보행자(통합)"] == pytest.approx(0.3)


def test_type_sentence_uses_test_lift_in_half_steps():
    rule = load_type_rule(M2_MANIFEST)
    assert "평균의 약 2배" in type_sentence("보행자(통합)", rule)
    assert "평균의 약 2.5배" in type_sentence("차량단독", rule)
    assert "%" not in type_sentence("추돌", rule)


# ------------------------------------------------------------------ M4 조건 문장
def test_condition_rule_and_phrasing():
    rule = load_condition_rule(M4_MANIFEST)
    assert rule["고속·도시고속(101,102)"] == {"rain_night": 1.412, "heavy_rain": 1.253}   # 안개는 서비스 문장에서 제외(12/3)
    t = condition_sentence("rain_night", 1.397, "시군도(107)", False)
    assert "이 도로 유형(시군도)" in t and "1.4배" in t and "(107)" not in t and " x " not in t
    assert "약한 비보다" in condition_sentence("heavy_rain", 1.25, "고속·도시고속(101,102)", True)
    with pytest.raises(ValueError):
        condition_sentence("fog", 1.24, "고속·도시고속(101,102)", True)


def test_fog_is_excluded_from_service_sentences():
    """고속도로 안개(6년 313건, test 배수 1.09)는 확정 목록에 있어도 문장·배지를 내지 않는다."""
    rule = load_condition_rule(M4_MANIFEST)
    c, labels = condition_sentences(101, rule, ("fog",), set())
    assert labels == [] and len(c) == 1 and "안개" not in c[0]["text"] and not c[0]["text"].startswith("이번처럼")
    c, labels = condition_sentences(101, rule, ("rain_night", "fog"), set())
    assert labels == ["비 오는 밤"] and len(c) == 1


def test_condition_once_per_group_when_neutral():
    rule = load_condition_rule(M4_MANIFEST)
    shown = set()
    a, la = condition_sentences(107, rule, (), shown)
    b, lb = condition_sentences(107, rule, (), shown)
    c, _ = condition_sentences(103, rule, (), shown)   # 일반국도는 시험 manifest에 없음
    assert len(a) == 1 and b == [] and c == [] and la == lb == []


def test_condition_now_labels_every_section_but_sentence_once():
    rule = load_condition_rule(M4_MANIFEST)
    shown = set()
    a, la = condition_sentences(101, rule, ("rain_night", "heavy_rain"), shown)
    b, lb = condition_sentences(102, rule, ("rain_night", "heavy_rain"), shown)   # 같은 도로 유형(고속)
    assert len(a) == 2 and b == [] and la == lb == ["비 오는 밤", "강한 비"]
    assert all(x["text"].startswith("이번처럼") for x in a)
    # 켜진 조건이 이 도로 유형 규칙에 없으면(안개 × 시군도) 일반 문장으로
    c, lc = condition_sentences(107, rule, ("fog",), set())
    assert len(c) == 1 and lc == [] and not c[0]["text"].startswith("이번처럼")


def test_unknown_condition_name_fails_loudly():
    with pytest.raises(ValueError):
        load_condition_rule({"sentences": [{"도로그룹": "시군도(107)", "조건": "폭염(30℃ 이상)", "운영_IRR": 1.1}]})


# ------------------------------------------------------------------ 실제 manifest (있을 때만)
@pytest.mark.skipif(not (ROOT / "data/model_outputs/m4_sentence_rule.json").exists(), reason="manifest 없음")
def test_real_manifests_load():
    out = ROOT / "data/model_outputs"
    t = load_type_rule(json.loads((out / "m2_sentence_rule.json").read_text(encoding="utf-8")))
    c = load_condition_rule(json.loads((out / "m4_sentence_rule.json").read_text(encoding="utf-8")))
    d = json.loads((out / "ctx_defaults.json").read_text(encoding="utf-8"))["table"]
    assert set(t) == {"보행자(통합)", "차량단독", "추돌", "정면충돌"}
    assert sum(len(v) for v in c.values()) == 6   # 확정 7개에서 고속도로 안개 제외
    assert len(d) == 12 * 24 * 2


# ------------------------------------------------------------------ 주의 구간 고르기 (12/3)
from engine.v1.rules import (basis_phrase, count_badge, load_severity_rule, min_separation_m,  # noqa: E402
                             sections_wanted, severity_hit, severity_sentence, tiered_sections)


def _flags(n, *ranges):
    f = [False] * n
    for a, b in ranges:
        for i in range(a, b + 1):
            f[i] = True
    return f


def test_sections_wanted_and_separation_scale_with_route_length():
    assert [sections_wanted(k) for k in (8, 49, 50, 149, 150, 212)] == [3, 3, 4, 4, 5, 5]
    assert min_separation_m(8) == 500 and min_separation_m(109) == pytest.approx(2180) and min_separation_m(400) == 5000


def test_tiered_enough_in_strict_tier_ignores_lower_tiers():
    L = [1000] * 40   # 링크 1km씩
    strict = _flags(40, (2, 2), (12, 12), (22, 22))
    loose = _flags(40, (0, 30))
    got = tiered_sections([strict, loose], L, want=3, min_sep_m=500, score=lambda i, j: -i)
    assert [(g["i"], g["j"], g["tier"]) for g in got] == [(2, 2, 0), (12, 12, 0), (22, 22, 0)]


def test_tiered_adds_only_new_places_and_keeps_core_narrow():
    """상위 1% 구간이 1곳뿐이면 다음 분위에서 보태되, 이미 잡힌 곳을 넓히지 않고 구간마다 자기 분위를 가진다."""
    L = [1000] * 40
    strict = _flags(40, (10, 10))
    loose = _flags(40, (8, 12), (20, 21), (30, 30))   # (8~12)는 이미 잡힌 10을 포함 → 건너뜀
    got = tiered_sections([strict, loose], L, want=3, min_sep_m=500, score=lambda i, j: j - i)
    assert [(g["i"], g["j"], g["tier"]) for g in got] == [(10, 10, 0), (20, 21, 1), (30, 30, 1)]


def test_tiered_groups_nearby_sections():
    """한 동네에 몰린 구간은 하나만 보여 주고 near로 센다 → 모자란 수는 다음 분위에서 채운다(212km 경로 쏠림)."""
    L = [100] * 2000   # 200km
    strict = _flags(2000, (5, 6), (12, 12), (20, 21))                 # 출발 2km 안에 3곳
    loose = _flags(2000, (5, 6), (12, 12), (20, 21), (900, 905), (1500, 1502))
    score = {(5, 6): 5.0, (12, 12): 9.0, (20, 21): 7.0, (900, 905): 3.0, (1500, 1502): 2.0}
    got = tiered_sections([strict, loose], L, want=3, min_sep_m=4000, score=lambda i, j: score[(i, j)])
    assert [(g["i"], g["tier"], g["near"]) for g in got] == [(12, 0, 2), (900, 1, 0), (1500, 1, 0)]


def test_tiered_no_flags_returns_empty():
    assert tiered_sections([[False] * 5, [False] * 5], [100] * 5, 3, 500, lambda i, j: 0) == []


def test_count_badge_never_contradicts_the_count_sentence():
    assert count_badge([1, 0, 0, 1, 2, 2, 7]) == "frequent"   # 증평 구간(합계 13건): 이전에는 '드러나지 않음'이었다
    assert count_badge([19]) == "frequent" and count_badge([3]) == "frequent"
    assert count_badge([0, 0]) == "hidden" and count_badge([1, 1]) == "hidden" and count_badge([2]) == "hidden"
    assert count_badge([1, 1, 1]) is None and count_badge([2, 2, 2, 2]) is None   # 3건 이상인 곳은 없지만 합계가 큼
    assert count_badge([]) is None


def test_basis_phrase_and_sentences():
    assert basis_phrase("default", False) == ""
    assert basis_phrase("trip", False) == "이번 주행 시각 기준으로, "
    assert basis_phrase("context", True) == "이번 주행 시각·날씨 기준으로, "
    rule = load_type_rule(M2_MANIFEST)
    assert type_sentence("추돌", rule, "이번 주행 시각 기준으로, ").startswith("이번 주행 시각 기준으로, 사고가 난다면 추돌 사고")
    assert type_sentence("추돌", rule).startswith("사고가 난다면")


M3_MANIFEST = {"selected_m": 1.5, "base_train": 0.01387, "show_number": True, "test_result": {"lift": 3.33},
               "deployed_model_check": {"base": 0.01352}}


def test_severity_rule_threshold_and_group_level_number():
    """사망 문장은 보정 구간에서 고정한 기준으로만 내고, 숫자는 구간별 값이 아니라 검증 집단의 배수다."""
    rule = load_severity_rule(M3_MANIFEST)
    assert rule == {"m": 1.5, "base": 0.01352, "lift": 3.33, "show_number": True}   # base는 배포 모델 기준
    assert not severity_hit(0.0202, rule) and severity_hit(0.0203, rule) and severity_hit(0.2, rule)
    assert severity_sentence(rule) == ("사고가 나면 사망 사고로 이어질 위험이 전국 평균보다 높은 구간이에요"
                                       "(검증에서 이 기준에 든 사고의 사망 비율은 평균의 약 3.5배).")
    s = severity_sentence(rule, "이번 주행 시각·날씨 기준으로, ")
    assert s.startswith("이번 주행 시각·날씨 기준으로, ") and "전국 평균(모든 시간대·날씨)보다 높은" in s


def test_severity_rule_without_number_or_without_rule():
    rule = load_severity_rule({**M3_MANIFEST, "show_number": False})
    assert severity_sentence(rule) == "사고가 나면 사망 사고로 이어질 위험이 전국 평균보다 높은 구간이에요."
    assert load_severity_rule({"selected_m": None}) is None and not severity_hit(0.9, None)
    assert load_severity_rule({"selected_m": 2.0, "base_train": 0.014, "test_result": {"lift": 4.0}})["base"] == 0.014


# ------------------------------------------------------------------ 보행자 사고 주의 구간 (12/3 곱 채널)
from engine.v1.rules import blocked_near, pedestrian_sections, pedestrian_sentences  # noqa: E402


def test_blocked_near_marks_shown_sections_and_their_surroundings():
    b = blocked_near([100] * 30, [(10, 11)], 300)   # 구간 10~11과 앞뒤 300m 미만
    assert [i for i, x in enumerate(b) if x] == list(range(7, 15))
    assert not any(blocked_near([100] * 30, [], 300))


def test_pedestrian_sections_skip_m1_sections_and_take_at_most_two():
    L = [100] * 100
    strict = _flags(100, (10, 11), (40, 40), (60, 61), (90, 90))   # (10~11)은 M1이 이미 고른 구간
    got = pedestrian_sections([strict], L, [(10, 11)], 500, lambda i, j: {40: 3.0, 60: 9.0, 90: 5.0}[i])
    assert [(g["i"], g["j"]) for g in got] == [(60, 61), (90, 90)]


def test_pedestrian_sections_ignore_places_next_to_m1_sections_and_use_lower_tier():
    L = [100] * 100
    strict = _flags(100, (13, 13))                # M1 구간(10~11) 바로 옆 → 제외
    loose = _flags(100, (13, 13), (70, 72))
    got = pedestrian_sections([strict, loose], L, [(10, 11)], 500, lambda i, j: 1.0)
    assert [(g["i"], g["j"], g["tier"]) for g in got] == [(70, 72, 1)]
    assert pedestrian_sections([strict, loose], L, [], 500, lambda i, j: 1.0)[0]["i"] == 13   # M1 구간이 없으면 잡힌다
    assert pedestrian_sections([[False] * 100], L, [], 500, lambda i, j: 1.0) == []


def test_pedestrian_sentences_have_no_predicted_values():
    s = pedestrian_sentences(3, 4, 11, 0, "500m")
    assert [x["kind"] for x in s] == ["risk", "info", "reason"]
    assert "상위 3%" in s[0]["text"] and "보행자 사고는 4건" in s[1]["text"] and "전체 사고 11건" in s[1]["text"]
    assert not any("배" in x["text"] for x in s)   # 구간별 배수·확률을 적지 않는다
    assert len(pedestrian_sentences(1, 0, 2, 2, "2km")) == 4
