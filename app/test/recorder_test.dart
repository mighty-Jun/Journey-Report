// 주행 기록·보내기 대기 시험: 가짜 위치 공급원 + 임시 폴더.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:geolocator/geolocator.dart';
import 'package:journey_app/src/recorder.dart';
import 'package:journey_app/src/trip_store.dart';

class FakeSource implements LocationSource {
  FakeSource({this.access = LocationAccess.granted});
  LocationAccess access;
  final controller = StreamController<GpsPoint>.broadcast();

  @override
  Future<LocationAccess> ensureAccess() async => access;

  @override
  Stream<GpsPoint> positions() => controller.stream;
}

Position pos({required int t, double lat = 37.0, double lon = 127.0, double acc = 5, double spd = 10, double hdg = 90}) =>
    Position(
      latitude: lat,
      longitude: lon,
      timestamp: DateTime.fromMillisecondsSinceEpoch(t),
      accuracy: acc,
      altitude: 0,
      altitudeAccuracy: 0,
      heading: hdg,
      headingAccuracy: 0,
      speed: spd,
      speedAccuracy: 0,
    );

void main() {
  late Directory tmp;
  late TripStore store;
  late FakeSource src;
  late TripRecorder rec;
  var now = DateTime(2026, 11, 30, 8, 0, 0);

  setUp(() async {
    tmp = await Directory.systemTemp.createTemp('journey_test');
    store = TripStore(tmp);
    src = FakeSource();
    now = DateTime(2026, 11, 30, 8, 0, 0);
    rec = TripRecorder(source: src, store: store, clock: () => now);
  });

  tearDown(() async {
    rec.dispose();
    await tmp.delete(recursive: true);
  });

  group('GpsPoint.fromPosition', () {
    test('정상 값은 그대로, 소수 자리는 줄여서', () {
      final j = GpsPoint.fromPosition(pos(t: 1000, acc: 6.04, spd: 11.234, hdg: 85.06)).toJson();
      expect(j, {'t': 1000, 'lat': 37.0, 'lon': 127.0, 'acc': 6.0, 'spd': 11.23, 'hdg': 85.1});
    });

    test('서버가 거부하는 값(음수 속도·정확도, 360 넘는 방향)은 그 필드만 뺀다', () {
      final j = GpsPoint.fromPosition(pos(t: 1, acc: -1, spd: -1, hdg: 400)).toJson();
      expect(j.keys, ['t', 'lat', 'lon']);
      final j2 = GpsPoint.fromPosition(pos(t: 1, spd: 5, hdg: 400)).toJson();
      expect(j2.containsKey('hdg'), isFalse);
      expect(j2['spd'], 5.0);
    });

    test('멈춰 있을 때(초속 1m 미만)는 진행 방향을 보내지 않는다', () {
      final j = GpsPoint.fromPosition(pos(t: 1, spd: 0.3, hdg: 120)).toJson();
      expect(j.containsKey('hdg'), isFalse);
      expect(j['spd'], 0.3);
    });
  });

  test('권한이 없으면 시작하지 않고 이유를 돌려준다', () async {
    src.access = LocationAccess.deniedForever;
    final err = await rec.start();
    expect(err, contains('설정'));
    expect(rec.isRecording, isFalse);
    src.access = LocationAccess.serviceOff;
    expect(await rec.start(), contains('위치 서비스'));
  });

  test('기록 → 종료하면 업로드 형식(4.2)으로 보내기 대기에 저장된다', () async {
    expect(await rec.start(), isNull);
    expect(rec.isRecording, isTrue);
    for (var i = 0; i < 5; i++) {
      src.controller.add(GpsPoint.fromPosition(pos(t: 1000 + i * 1000, lat: 37 + i * 0.0001)));
    }
    src.controller.add(GpsPoint.fromPosition(pos(t: 3000))); // 되감긴 시각 → 버림
    await Future<void>.delayed(Duration.zero);
    expect(rec.pointCount, 5);

    now = now.add(const Duration(minutes: 32));
    final r = await rec.stop();
    expect(r.pendingId, isNotNull);
    expect(r.nPoints, 5);
    expect(rec.isRecording, isFalse);

    final pending = await store.listPending();
    expect(pending.single.nPoints, 5);
    final body = await store.readPending(pending.single.id);
    expect(body['source'], 'app');
    expect(body['started_at'], matches(RegExp(r'^2026-11-30T08:00:00[+-]\d{2}:\d{2}$')));
    expect(body['ended_at'], matches(RegExp(r'^2026-11-30T08:32:00[+-]\d{2}:\d{2}$')));
    final pts = body['points'] as List;
    expect(pts.first, {'t': 1000, 'lat': 37.0, 'lon': 127.0, 'acc': 5.0, 'spd': 10.0, 'hdg': 90.0});
    expect(await store.readActive(), isNull); // 기록 중 임시 파일은 지워짐
  });

  test('점이 2개 미만이면 저장하지 않는다', () async {
    await rec.start();
    src.controller.add(GpsPoint.fromPosition(pos(t: 1000)));
    await Future<void>.delayed(Duration.zero);
    final r = await rec.stop();
    expect(r.pendingId, isNull);
    expect(r.discardedReason, isNotNull);
    expect(await store.listPending(), isEmpty);
  });

  test('강제 종료된 기록(active)을 되살려 보내기 대기로 옮긴다', () async {
    // 앱이 기록 도중 죽은 상황을 파일로 흉내 낸다. 마지막 줄은 잘려 있다.
    await store.startActive(DateTime(2026, 11, 30, 7, 0));
    await store.appendPoints([
      {'t': 1795000000000, 'lat': 37.1, 'lon': 127.1},
      {'t': 1795000001000, 'lat': 37.2, 'lon': 127.2},
    ]);
    await File('${tmp.path}/active/points.jsonl').writeAsString('{"t": 17950000', mode: FileMode.append);

    final r = await rec.recoverInterrupted();
    expect(r?.nPoints, 2);
    expect(await store.readActive(), isNull);
    final body = await store.readPending((await store.listPending()).single.id);
    expect((body['points'] as List).length, 2);
    expect(jsonEncode(body), isNot(contains('17950000,'))); // 잘린 줄은 버림
  });

  test('보내기 대기 파일 지우기·전부 지우기', () async {
    final id = await store.savePending(
        startedAt: DateTime(2026, 11, 30, 9), endedAt: DateTime(2026, 11, 30, 10), points: [
      {'t': 1, 'lat': 37.0, 'lon': 127.0},
      {'t': 2, 'lat': 37.0, 'lon': 127.0},
    ]);
    expect((await store.listPending()).single.id, id);
    await store.deletePending(id);
    expect(await store.listPending(), isEmpty);
    await store.savePending(startedAt: DateTime(2026, 11, 30, 9), endedAt: DateTime(2026, 11, 30, 10), points: []);
    await store.startActive(DateTime(2026, 11, 30, 11));
    await store.deleteAll();
    expect(await store.listPending(), isEmpty);
    expect(await store.readActive(), isNull);
  });
}
