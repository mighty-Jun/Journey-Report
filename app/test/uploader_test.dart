// 업로드·재전송·동의 재전송 시험: 가짜 서버(http MockClient).
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:journey_app/src/settings.dart';
import 'package:journey_app/src/trip_store.dart';
import 'package:journey_app/src/uploader.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'report_test.dart' show loadContractExample;

http.Response jsonRes(Object body, [int status = 200]) =>
    http.Response.bytes(utf8.encode(jsonEncode(body)), status, headers: {'content-type': 'application/json'});

http.Response errRes(String code, int status) => jsonRes({
      'error': {'code': code, 'message': '오류 $code'}
    }, status);

void main() {
  late Directory tmp;
  late TripStore store;

  setUp(() async {
    SharedPreferences.setMockInitialValues({});
    tmp = await Directory.systemTemp.createTemp('journey_up');
    store = TripStore(tmp);
  });

  tearDown(() => tmp.delete(recursive: true));

  Future<String> savePending() => store.savePending(
        startedAt: DateTime(2026, 11, 30, 8),
        endedAt: DateTime(2026, 11, 30, 8, 30),
        points: [
          {'t': 1, 'lat': 37.0, 'lon': 127.0},
          {'t': 1001, 'lat': 37.0001, 'lon': 127.0},
        ],
      );

  test('성공하면 리포트를 받고 기기의 궤적 파일을 지운다', () async {
    final calls = <String>[];
    Map<String, dynamic>? sentBody;
    final client = MockClient((req) async {
      calls.add('${req.method} ${req.url.path}');
      expect(req.headers['X-Dev-User'], startsWith('app-'));
      if (req.url.path == '/v1/me/consent') return jsonRes({'consent_version': kConsentVersion});
      sentBody = jsonDecode(req.body) as Map<String, dynamic>;
      return jsonRes({'trip_id': 't1', 'report': loadContractExample()});
    });
    final settings = await AppSettings.load(client: client);
    await settings.giveConsent();
    final up = TripUploader(store: store, settings: settings);
    final id = await savePending();

    final out = await up.upload(id);
    expect(out.ok, isTrue);
    expect(out.result!.tripId, 't1');
    expect(out.result!.report.sections, hasLength(2));
    expect(calls, ['POST /v1/me/consent', 'POST /v1/trips']); // 동의 기록을 먼저 서버에 보냄
    expect(sentBody!['points'], hasLength(2));
    expect(await store.listPending(), isEmpty);
    expect(up.uploadsDone, 1);
    expect(settings.consentSynced, isTrue);
  });

  test('연결 실패면 파일을 남겨 두고, retryAll은 다음 기회에 다시 보낸다', () async {
    var online = false;
    final client = MockClient((req) async {
      if (!online) throw const SocketException('offline');
      if (req.url.path == '/v1/me/consent') return jsonRes({});
      return jsonRes({'trip_id': 't2', 'report': loadContractExample()});
    });
    final settings = await AppSettings.load(client: client);
    await settings.giveConsent();
    final up = TripUploader(store: store, settings: settings);
    final id = await savePending();

    final out = await up.upload(id);
    expect(out.ok, isFalse);
    expect(out.error!.isNetwork, isTrue);
    expect((await store.listPending()).single.id, id);
    expect(up.lastErrors[id], isNotNull);

    online = true;
    expect(await up.retryAll(), 1);
    expect(await store.listPending(), isEmpty);
  });

  test('서버에 동의 기록이 없으면(consent_required) 동의를 다시 보내고 한 번 더 시도한다', () async {
    var consented = false;
    var tripCalls = 0;
    final client = MockClient((req) async {
      if (req.url.path == '/v1/me/consent') {
        consented = true;
        return jsonRes({});
      }
      tripCalls++;
      return consented ? jsonRes({'trip_id': 't3', 'report': loadContractExample()}) : errRes('consent_required', 403);
    });
    final settings = await AppSettings.load(client: client);
    await settings.giveConsent();
    await settings.markConsentSynced(); // 앱은 보냈다고 알지만 서버가 재시작돼 기록이 사라진 상황
    final up = TripUploader(store: store, settings: settings);
    final out = await up.upload(await savePending());
    expect(out.ok, isTrue);
    expect(tripCalls, 2);
  });

  test('기록 자체의 문제(too_short)는 retryAll이 다시 보내지 않는다', () async {
    var tripCalls = 0;
    final client = MockClient((req) async {
      if (req.url.path == '/v1/me/consent') return jsonRes({});
      tripCalls++;
      return errRes('too_short', 422);
    });
    final settings = await AppSettings.load(client: client);
    await settings.giveConsent();
    final up = TripUploader(store: store, settings: settings);
    final id = await savePending();
    final out = await up.upload(id);
    expect(out.error!.isPermanent, isTrue);
    expect(out.error!.message, '오류 too_short'); // 서버 메시지를 그대로 보여 준다
    await up.retryAll();
    expect(tripCalls, 1);
    await up.discard(id);
    expect(await store.listPending(), isEmpty);
  });
}
