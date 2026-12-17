// 리포트 JSON 읽기 시험: 계약 예시(contracts/report.example.json)와 이상한 입력에 대한 견고성.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:journey_app/src/format.dart';
import 'package:journey_app/src/report.dart';

/// 서버 가짜 엔진과 같은 파일을 쓴다(분담계획서 4절: 앱 목업과 가짜 엔진이 같은 파일).
Map<String, dynamic> loadContractExample() =>
    jsonDecode(File('../contracts/report.example.json').readAsStringSync()) as Map<String, dynamic>;

void main() {
  test('계약 예시를 빠짐없이 읽는다', () {
    final r = Report.fromJson(loadContractExample());
    expect(r.schemaVersion, 1);
    expect(r.engineVersion, 'fake');
    expect(r.summary.distanceKm, 12.4);
    expect(r.summary.durationMin, 32);
    expect(r.summary.roadMix.map((m) => m.name), ['특별·광역시도', '일반국도']);
    expect(r.summary.headline, isNotEmpty);
    expect(r.sections, hasLength(2));
    final s1 = r.sections.first;
    expect(s1.id, 's1');
    expect(s1.rank, 1);
    expect(s1.lengthM, 640);
    expect(s1.badges.single.label, '최근 사고 잦음');
    expect(s1.sentences.map((x) => x.kind), ['risk', 'info', 'type', 'condition', 'reason']);
    expect(r.sections[1].badges.single.code, 'not_designated');
    expect(r.notices, hasLength(2));
    expect(r.sectionById('s2'), same(r.sections[1]));
    expect(r.raw['route'], isA<Map>()); // 지도에는 원본 그대로 넘긴다
  });

  test('주의 구간 0개, 값이 없는 필드는 null', () {
    final r = Report.fromJson({
      'schema_version': 1,
      'summary': {'distance_km': 3.2},
      'sections': [],
    });
    expect(r.sections, isEmpty);
    expect(r.summary.durationMin, isNull); // 화면에서 숨긴다
    expect(r.summary.headline, isNull);
    expect(r.summary.roadMix, isEmpty);
    expect(r.notices, isEmpty);
  });

  test('모르는 필드·모르는 kind·형식이 다른 값에도 죽지 않는다', () {
    final r = Report.fromJson({
      'summary': 'oops',
      'future_field': {'x': 1},
      'sections': [
        {
          'id': 's9',
          'rank': '1', // 문자열이 오면 숨김
          'length_m': 410.6,
          'badges': [{'code': 'new_badge', 'label': '새 배지'}, 'bad', {'code': 'no_label'}],
          'sentences': [{'kind': 'brand_new_kind', 'text': '새 문장'}, {'kind': 'risk'}, 3],
        },
        'not a map',
      ],
      'notices': ['a', 1],
    });
    expect(r.summary.distanceKm, isNull);
    expect(r.sections, hasLength(1));
    final s = r.sections.single;
    expect(s.rank, isNull);
    expect(s.lengthM, 410.6);
    expect(s.badges.map((b) => b.label), ['새 배지']);
    expect(s.sentences.single.kind, 'brand_new_kind');
    expect(r.notices, ['a', '1']);
  });

  test('주행 목록 한 줄', () {
    final t = TripSummary.fromJson({
      'trip_id': 'abc',
      'started_at': '2026-11-20T08:10:00+09:00',
      'distance_m': 12400.0,
      'n_sections': 2,
      'engine_version': 'fake',
    });
    expect(t.tripId, 'abc');
    expect(t.nSections, 2);
    expect(formatIso(t.startedAt), contains('11월 20일'));
  });

  group('format', () {
    test('서버로 보내는 시각에는 시간대 오프셋이 붙는다', () {
      final s = isoWithOffset(DateTime(2026, 11, 30, 8, 5, 9));
      expect(s, matches(RegExp(r'^2026-11-30T08:05:09[+-]\d{2}:\d{2}$')));
      // 서버(파이썬 datetime.fromisoformat)와 같은 방식으로 다시 읽으면 같은 순간이어야 한다
      expect(DateTime.parse(s).toUtc(), DateTime(2026, 11, 30, 8, 5, 9).toUtc());
    });

    test('경과 시간·거리 표시', () {
      expect(formatElapsed(const Duration(minutes: 12, seconds: 3)), '12:03');
      expect(formatElapsed(const Duration(hours: 1, minutes: 2, seconds: 3)), '1:02:03');
      expect(formatMeters(640), '640 m');
      expect(formatMeters(12400), '12.4 km');
    });
  });
}
