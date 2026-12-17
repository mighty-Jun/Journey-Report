// 로그인 (B 담당 범위, 분담계획서 3절): Firebase Authentication 이메일/비밀번호.
//
// 무엇: Firebase의 공식 Auth REST API(Identity Toolkit)로 로그인·가입·토큰 갱신을 한다.
//       서버에는 `Authorization: Bearer <ID 토큰>`을 보내고, 서버는 firebase-admin으로 검증한다(server/auth.py).
// 왜 REST인가: 프로젝트에 켜져 있는 로그인 방식이 이메일/비밀번호 하나뿐이다. 이 경우 firebase_auth SDK가 주는 것은
//       토큰 보관·갱신뿐인데, SDK는 Android 앱 등록과 google-services.json, Gradle 플러그인이 필요하다.
//       REST는 웹 API 키 하나면 되고, 가짜 서버(http MockClient)로 전부 시험할 수 있다.
// 한계: Google 계정 로그인 같은 다른 방식은 지원하지 않는다(붙이려면 firebase_auth·google_sign_in으로 바꾼다).
//
// - 웹 API 키는 빌드할 때 넣는다: flutter build apk --dart-define=FIREBASE_API_KEY=...
//   키가 없으면 로그인을 쓰지 않는 개발 모드(X-Dev-User)로 동작한다(서버 AUTH_MODE=dev와 짝).
// - 기기에 남기는 것: 갱신 토큰, uid, 이메일(shared_preferences, 앱 전용 저장소). 비밀번호와 ID 토큰은 저장하지 않는다.
// - ID 토큰은 1시간짜리다. 만료 5분 전부터는 서버를 부르기 전에 갱신한다.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

const kFirebaseApiKey = String.fromEnvironment('FIREBASE_API_KEY');

class AuthException implements Exception {
  AuthException(this.code, this.message);

  /// Firebase 오류 코드(EMAIL_EXISTS, INVALID_LOGIN_CREDENTIALS …) 또는 앱이 붙인 network.
  final String code;
  final String message;

  @override
  String toString() => '$message ($code)';
}

String _message(String code) {
  // WEAK_PASSWORD는 "WEAK_PASSWORD : Password should be at least 6 characters"처럼 설명이 붙어 온다.
  final key = code.split(RegExp(r'\s*:\s*')).first.trim();
  return switch (key) {
    'EMAIL_EXISTS' => '이미 가입된 이메일이에요. 로그인해 주세요.',
    'EMAIL_NOT_FOUND' || 'INVALID_PASSWORD' || 'INVALID_LOGIN_CREDENTIALS' => '이메일 또는 비밀번호가 맞지 않아요.',
    'INVALID_EMAIL' || 'MISSING_EMAIL' => '이메일 형식이 올바르지 않아요.',
    'WEAK_PASSWORD' || 'MISSING_PASSWORD' => '비밀번호는 6자 이상이어야 해요.',
    'USER_DISABLED' => '사용이 중지된 계정이에요.',
    'TOO_MANY_ATTEMPTS_TRY_LATER' => '시도가 너무 많았어요. 잠시 뒤 다시 해 주세요.',
    'OPERATION_NOT_ALLOWED' => '이 로그인 방식이 꺼져 있어요(Firebase 콘솔 설정).',
    'CREDENTIAL_TOO_OLD_LOGIN_AGAIN' => '보안을 위해 다시 로그인한 뒤 시도해 주세요.',
    'TOKEN_EXPIRED' || 'INVALID_REFRESH_TOKEN' || 'USER_NOT_FOUND' || 'INVALID_ID_TOKEN' => '로그인이 만료됐어요. 다시 로그인해 주세요.',
    'network' => '로그인 서버에 연결하지 못했어요. 인터넷 연결을 확인해 주세요.',
    _ => '로그인 처리 중 오류가 났어요.',
  };
}

class AuthService extends ChangeNotifier {
  AuthService._(this._prefs, this._http, this.apiKey, this._now);

  /// [client]·[now]는 시험에서만 넘긴다. [apiKey]가 비어 있으면 로그인을 쓰지 않는다.
  static Future<AuthService> load({http.Client? client, String apiKey = kFirebaseApiKey, DateTime Function()? now}) async {
    final s = AuthService._(await SharedPreferences.getInstance(), client ?? http.Client(), apiKey, now ?? DateTime.now);
    s._refreshToken = s._prefs.getString('auth_refresh_token');
    s._uid = s._prefs.getString('auth_uid');
    s._email = s._prefs.getString('auth_email');
    return s;
  }

  final SharedPreferences _prefs;
  final http.Client _http;
  final String apiKey;
  final DateTime Function() _now;

  String? _refreshToken, _uid, _email, _idToken;
  DateTime? _expiresAt;
  Future<String>? _refreshing;

  /// 로그인을 쓰는 빌드인가. false면 개발 모드(X-Dev-User).
  bool get enabled => apiKey.isNotEmpty;
  bool get signedIn => _refreshToken != null;
  String? get email => _email;
  String? get uid => _uid;

  static const _idt = 'https://identitytoolkit.googleapis.com/v1/accounts';
  static const _sts = 'https://securetoken.googleapis.com/v1/token';
  static const _timeout = Duration(seconds: 20);

  Future<Map<String, dynamic>> _post(Uri url, {Map<String, dynamic>? json, Map<String, String>? form}) async {
    http.Response r;
    try {
      r = await (json != null
              ? _http.post(url, headers: {'Content-Type': 'application/json'}, body: jsonEncode(json))
              : _http.post(url, body: form))
          .timeout(_timeout);
    } on TimeoutException {
      throw AuthException('network', _message('network'));
    } on SocketException {
      throw AuthException('network', _message('network'));
    } on http.ClientException {
      throw AuthException('network', _message('network'));
    }
    dynamic body;
    try {
      body = r.bodyBytes.isEmpty ? null : jsonDecode(utf8.decode(r.bodyBytes));
    } on FormatException {
      body = null;
    }
    if (r.statusCode != 200) {
      final dynamic err = body is Map ? body['error'] : null;
      final code = (err is Map ? err['message'] : null)?.toString() ?? 'http_${r.statusCode}';
      throw AuthException(code, _message(code));
    }
    return (body as Map).cast<String, dynamic>();
  }

  Uri _u(String base, [String method = '']) => Uri.parse('$base$method?key=$apiKey');

  Future<void> _store(Map<String, dynamic> m, {String? emailFallback}) async {
    _idToken = (m['idToken'] ?? m['id_token'])?.toString();
    _refreshToken = (m['refreshToken'] ?? m['refresh_token'])?.toString();
    _uid = (m['localId'] ?? m['user_id'])?.toString() ?? _uid;
    _email = m['email']?.toString() ?? emailFallback ?? _email;
    final sec = int.tryParse('${m['expiresIn'] ?? m['expires_in'] ?? ''}') ?? 3600;
    _expiresAt = _now().add(Duration(seconds: sec));
    await _prefs.setString('auth_refresh_token', _refreshToken!);
    if (_uid != null) await _prefs.setString('auth_uid', _uid!);
    if (_email != null) await _prefs.setString('auth_email', _email!);
  }

  Future<void> _sign(String method, String email, String password) async {
    final m = await _post(_u(_idt, method),
        json: {'email': email.trim(), 'password': password, 'returnSecureToken': true});
    await _store(m, emailFallback: email.trim());
    notifyListeners();
  }

  Future<void> signIn(String email, String password) => _sign(':signInWithPassword', email, password);

  Future<void> signUp(String email, String password) => _sign(':signUp', email, password);

  /// 비밀번호 재설정 메일을 보낸다.
  Future<void> sendPasswordReset(String email) async {
    await _post(_u(_idt, ':sendOobCode'), json: {'requestType': 'PASSWORD_RESET', 'email': email.trim()});
  }

  Future<void> signOut() async {
    _idToken = _refreshToken = _uid = _email = null;
    _expiresAt = null;
    for (final k in const ['auth_refresh_token', 'auth_uid', 'auth_email']) {
      await _prefs.remove(k);
    }
    notifyListeners();
  }

  /// 서버에 보낼 ID 토큰. 만료가 가까우면 갱신한다. 로그아웃 상태면 null.
  /// 갱신 토큰이 더 이상 유효하지 않으면(비밀번호 변경·계정 삭제 등) 로그아웃하고 AuthException을 던진다.
  Future<String?> idToken() async {
    if (!signedIn) return null;
    final exp = _expiresAt;
    if (_idToken != null && exp != null && exp.difference(_now()) > const Duration(minutes: 5)) return _idToken;
    return _refreshing ??= _refresh().whenComplete(() => _refreshing = null);
  }

  Future<String> _refresh() async {
    try {
      final m = await _post(_u(_sts), form: {'grant_type': 'refresh_token', 'refresh_token': _refreshToken!});
      await _store(m);
      return _idToken!;
    } on AuthException catch (e) {
      if (e.code != 'network') await signOut(); // 갱신 토큰이 죽었다 → 로그인 화면으로
      rethrow;
    }
  }

  /// Firebase 계정 삭제. 로그인한 지 오래됐으면 CREDENTIAL_TOO_OLD_LOGIN_AGAIN이 난다.
  Future<void> deleteAccount() async {
    final t = await idToken();
    if (t == null) return;
    await _post(_u(_idt, ':delete'), json: {'idToken': t});
    await signOut();
  }
}
