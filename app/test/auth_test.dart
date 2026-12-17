// 로그인 시험: 가짜 Firebase·가짜 서버(http MockClient). 실제 Firebase를 부르지 않는다.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:journey_app/main.dart';
import 'package:journey_app/src/api.dart';
import 'package:journey_app/src/auth.dart';
import 'package:journey_app/src/settings.dart';
import 'package:journey_app/src/trip_store.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'recorder_test.dart' show FakeSource;

http.Response jsonRes(Object body, [int status = 200]) =>
    http.Response.bytes(utf8.encode(jsonEncode(body)), status, headers: {'content-type': 'application/json'});

http.Response fbError(String message, [int status = 400]) => jsonRes({
      'error': {'code': status, 'message': message}
    }, status);

/// 가짜 Firebase + 가짜 Journey 서버. 요청 기록을 남긴다.
class FakeBackend {
  final calls = <http.Request>[];
  int refreshCount = 0;
  http.Response? signInResponse;
  http.Response? refreshResponse;

  MockClient get client => MockClient((req) async {
        calls.add(req);
        final p = req.url.path;
        if (req.url.host == 'identitytoolkit.googleapis.com') {
          if (p.endsWith(':signInWithPassword') || p.endsWith(':signUp')) {
            return signInResponse ??
                jsonRes({'idToken': 'tokA', 'refreshToken': 'rt-1', 'expiresIn': '3600', 'localId': 'uid-1', 'email': 'a@b.kr'});
          }
          return jsonRes({});
        }
        if (req.url.host == 'securetoken.googleapis.com') {
          refreshCount++;
          return refreshResponse ??
              jsonRes({'id_token': 'tokB$refreshCount', 'refresh_token': 'rt-2', 'expires_in': '3600', 'user_id': 'uid-1'});
        }
        return jsonRes(p == '/v1/trips' ? {'trips': []} : {}); // Journey 서버
      });
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test('키가 없는 빌드는 로그인을 쓰지 않고 개발 모드 헤더를 보낸다', () async {
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: '');
    final settings = await AppSettings.load(client: be.client)..auth = auth;
    expect(auth.enabled, isFalse);
    await settings.api().listTrips();
    expect(be.calls.single.headers['X-Dev-User'], startsWith('app-'));
    expect(be.calls.single.headers.containsKey('Authorization'), isFalse);
  });

  test('로그인하면 토큰을 서버에 Bearer로 보내고, 갱신 토큰만 기기에 남긴다', () async {
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
    final settings = await AppSettings.load(client: be.client)..auth = auth;
    expect(auth.signedIn, isFalse);

    await auth.signIn(' a@b.kr ', 'secret-pw');
    expect(auth.signedIn, isTrue);
    expect(auth.email, 'a@b.kr');
    final signIn = be.calls.single;
    expect(signIn.url.queryParameters['key'], 'KEY');
    expect(jsonDecode(signIn.body), {'email': 'a@b.kr', 'password': 'secret-pw', 'returnSecureToken': true});

    await settings.api().listTrips();
    expect(be.calls.last.headers['Authorization'], 'Bearer tokA');
    expect(be.calls.last.headers.containsKey('X-Dev-User'), isFalse);

    final prefs = await SharedPreferences.getInstance();
    expect(prefs.getString('auth_refresh_token'), 'rt-1');
    final stored = prefs.getKeys().map((k) => '${prefs.get(k)}').join(' ');
    expect(stored.contains('secret-pw'), isFalse); // 비밀번호는 저장하지 않는다
    expect(stored.contains('tokA'), isFalse); // ID 토큰도 저장하지 않는다
  });

  test('앱을 다시 열면 저장된 갱신 토큰으로 새 ID 토큰을 받는다', () async {
    SharedPreferences.setMockInitialValues(
        {'auth_refresh_token': 'rt-1', 'auth_uid': 'uid-1', 'auth_email': 'a@b.kr'});
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
    expect(auth.signedIn, isTrue);
    expect(await auth.idToken(), 'tokB1');
    expect(be.calls.single.bodyFields, {'grant_type': 'refresh_token', 'refresh_token': 'rt-1'});
    expect(await auth.idToken(), 'tokB1'); // 아직 유효 → 다시 부르지 않는다
    expect(be.refreshCount, 1);
    expect((await SharedPreferences.getInstance()).getString('auth_refresh_token'), 'rt-2');
  });

  test('만료 5분 전부터는 갱신하고, 동시에 여러 번 불러도 갱신은 한 번', () async {
    var now = DateTime(2026, 12, 3, 9);
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY', now: () => now);
    await auth.signIn('a@b.kr', 'secret-pw');
    now = now.add(const Duration(minutes: 54));
    expect(await auth.idToken(), 'tokA');
    now = now.add(const Duration(minutes: 2)); // 56분 → 만료 4분 전
    final tokens = await Future.wait([auth.idToken(), auth.idToken(), auth.idToken()]);
    expect(tokens.toSet(), {'tokB1'});
    expect(be.refreshCount, 1);
  });

  test('갱신 토큰이 죽었으면 로그아웃하고, 서버 호출은 unauthorized로 끝난다', () async {
    SharedPreferences.setMockInitialValues({'auth_refresh_token': 'rt-dead', 'auth_uid': 'uid-1'});
    final be = FakeBackend()..refreshResponse = fbError('TOKEN_EXPIRED');
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
    final settings = await AppSettings.load(client: be.client)..auth = auth;
    await expectLater(settings.api().listTrips(),
        throwsA(isA<ApiException>().having((e) => e.code, 'code', 'unauthorized').having((e) => e.status, 'status', 401)));
    expect(auth.signedIn, isFalse);
    expect((await SharedPreferences.getInstance()).getString('auth_refresh_token'), isNull);
    expect(be.calls.where((c) => !c.url.host.endsWith('googleapis.com')), isEmpty); // 서버는 부르지 않았다
  });

  test('연결 실패로 갱신을 못 하면 로그인 상태를 유지한다(오프라인에서 로그아웃되면 안 된다)', () async {
    SharedPreferences.setMockInitialValues({'auth_refresh_token': 'rt-1', 'auth_uid': 'uid-1'});
    final client = MockClient((req) async => throw const SocketException('offline'));
    final auth = await AuthService.load(client: client, apiKey: 'KEY');
    final settings = await AppSettings.load(client: client)..auth = auth;
    await expectLater(settings.api().listTrips(),
        throwsA(isA<ApiException>().having((e) => e.isNetwork, 'isNetwork', isTrue)));
    expect(auth.signedIn, isTrue);
  });

  test('오류 코드를 사용자 문구로 바꾼다', () async {
    for (final (code, text) in const [
      ('INVALID_LOGIN_CREDENTIALS', '이메일 또는 비밀번호가 맞지 않아요.'),
      ('EMAIL_EXISTS', '이미 가입된 이메일이에요. 로그인해 주세요.'),
      ('WEAK_PASSWORD : Password should be at least 6 characters', '비밀번호는 6자 이상이어야 해요.'),
      ('TOO_MANY_ATTEMPTS_TRY_LATER', '시도가 너무 많았어요. 잠시 뒤 다시 해 주세요.'),
    ]) {
      final be = FakeBackend()..signInResponse = fbError(code);
      final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
      await expectLater(auth.signIn('a@b.kr', 'x'), throwsA(isA<AuthException>().having((e) => e.message, 'message', text)));
      expect(auth.signedIn, isFalse);
    }
  });

  test('로그아웃하면 기기에 남긴 로그인 정보를 지운다', () async {
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
    await auth.signIn('a@b.kr', 'secret-pw');
    await auth.signOut();
    expect(auth.signedIn, isFalse);
    expect(await auth.idToken(), isNull);
    final prefs = await SharedPreferences.getInstance();
    expect(prefs.getKeys().where((k) => k.startsWith('auth_')), isEmpty);
  });

  testWidgets('로그인 빌드: 로그인 화면 → 로그인 → 동의 화면', (tester) async {
    final be = FakeBackend();
    final auth = await AuthService.load(client: be.client, apiKey: 'KEY');
    final settings = await AppSettings.load(client: be.client);
    final store = TripStore(Directory.systemTemp.createTempSync('journey_a'));
    await tester.pumpWidget(JourneyApp(settings: settings, auth: auth, store: store, source: FakeSource()));

    expect(find.widgetWithText(FilledButton, '로그인'), findsOneWidget);
    expect(find.text('위치정보 수집·이용 동의'), findsNothing);

    await tester.tap(find.widgetWithText(FilledButton, '로그인')); // 빈 칸으로 누르면 서버를 부르지 않고 안내
    await tester.pump();
    expect(find.text('이메일 형식이 올바르지 않아요.'), findsOneWidget);
    expect(be.calls, isEmpty);

    await tester.enterText(find.widgetWithText(TextField, '이메일'), 'a@b.kr');
    await tester.enterText(find.widgetWithText(TextField, '비밀번호'), 'secret-pw');
    await tester.tap(find.widgetWithText(FilledButton, '로그인'));
    await tester.pumpAndSettle();

    expect(auth.signedIn, isTrue);
    expect(find.text('위치정보 수집·이용 동의'), findsOneWidget); // 계정마다 동의를 받는다
    await tester.pumpWidget(const SizedBox());
  });
}
