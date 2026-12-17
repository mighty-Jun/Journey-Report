// 앱 설정: 서버 주소, 개발 모드 사용자 ID, 위치정보 동의 상태. 기기에 저장한다(shared_preferences).
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';
import 'auth.dart';

/// 동의 문구 버전. 문구(consent_screen.dart)를 바꾸면 올린다 → 모든 사용자에게 동의 화면이 다시 뜬다.
const kConsentVersion = '2026-11-v1';

/// 빌드할 때 기본 서버 주소를 바꿀 수 있다: flutter run --dart-define=SERVER_URL=https://○○○.trycloudflare.com
/// 기본값은 에뮬레이터에서 본 개발 PC(10.0.2.2)다.
const kDefaultServer = String.fromEnvironment('SERVER_URL', defaultValue: 'http://10.0.2.2:8000');

class AppSettings extends ChangeNotifier {
  AppSettings._(this._prefs, http.Client? client) : _client = client ?? http.Client();

  /// [client]는 시험에서 가짜 서버를 끼울 때만 넘긴다.
  static Future<AppSettings> load({http.Client? client}) async =>
      AppSettings._(await SharedPreferences.getInstance(), client);

  final SharedPreferences _prefs;
  final http.Client _client; // 연결 재사용

  String get serverUrl => _prefs.getString('server_url') ?? kDefaultServer;

  /// 개발 모드(AUTH_MODE=dev)에서 서버가 사용자를 구분하는 값. 기기마다 처음 실행할 때 만든다.
  /// 같은 개발 서버를 팀원이 함께 써도 주행 이력이 섞이지 않게 하기 위해서다.
  String get devUser {
    var v = _prefs.getString('dev_user');
    if (v == null) {
      final r = Random.secure();
      v = 'app-${List.generate(6, (_) => r.nextInt(16).toRadixString(16)).join()}';
      _prefs.setString('dev_user', v);
    }
    return v;
  }

  String? get consentVersion => _prefs.getString('consent_version');
  DateTime? get consentAt => DateTime.tryParse(_prefs.getString('consent_at') ?? '');
  bool get hasConsent => consentVersion == kConsentVersion;

  /// 서버에 동의 기록을 보냈는지. 서버 저장소가 바뀌면(개발 서버 재시작 등) 업로드 때 다시 보낸다.
  bool get consentSynced => _prefs.getBool('consent_synced') ?? false;

  Future<void> setServerUrl(String v) async {
    await _prefs.setString('server_url', v.trim());
    await _prefs.setBool('consent_synced', false); // 다른 서버이므로 동의 기록을 다시 보낸다
    notifyListeners();
  }

  Future<void> setDevUser(String v) async {
    await _prefs.setString('dev_user', v.trim());
    await _prefs.setBool('consent_synced', false);
    notifyListeners();
  }

  Future<void> giveConsent() async {
    await _prefs.setString('consent_version', kConsentVersion);
    await _prefs.setString('consent_at', DateTime.now().toIso8601String());
    await _prefs.setBool('consent_synced', false);
    notifyListeners();
  }

  Future<void> markConsentSynced() => _prefs.setBool('consent_synced', true);

  Future<void> withdrawConsent() async {
    await _prefs.remove('consent_version');
    await _prefs.remove('consent_at');
    await _prefs.setBool('consent_synced', false);
    notifyListeners();
  }

  /// 로그인(auth.dart). 앱 시작 때 넣는다. 없거나 꺼져 있으면 개발 모드 헤더(X-Dev-User)를 쓴다.
  AuthService? auth;

  /// 계정이 바뀌면(로그인·로그아웃) 서버에 동의 기록을 다시 보내게 한다.
  Future<void> resetConsentSync() => _prefs.setBool('consent_synced', false);

  Future<Map<String, String>> _authHeaders() async {
    final a = auth;
    if (a == null || !a.enabled) return {'X-Dev-User': devUser};
    String? token;
    try {
      token = await a.idToken();
    } on AuthException catch (e) {
      throw ApiException(e.code == 'network' ? 'network' : 'unauthorized', e.message, e.code == 'network' ? 0 : 401);
    }
    if (token == null) throw ApiException('unauthorized', '로그인이 필요해요.', 401);
    return {'Authorization': 'Bearer $token'};
  }

  /// 현재 설정으로 만든 서버 호출기. 설정이 바뀌면 새로 만든다(가볍다).
  ApiClient api() => ApiClient(baseUrl: serverUrl, client: _client, authHeaders: _authHeaders);
}
