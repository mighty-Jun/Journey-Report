// 서버 호출 (분담계획서 4.4). 모든 경로는 /v1 아래.
//
// 인증: authHeaders가 정한다(settings.dart). 로그인 빌드는 {'Authorization': 'Bearer <Firebase ID 토큰>'},
// 개발 모드(AUTH_MODE=dev)는 {'X-Dev-User': ...}. 이 파일은 어느 쪽인지 모른다.
//
// 위치정보 원칙(7.3): 업로드 본문(좌표)을 로그로 찍지 않는다. 오류 메시지에도 넣지 않는다.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import 'report.dart';

typedef AuthHeaders = Future<Map<String, String>> Function();

class ApiException implements Exception {
  ApiException(this.code, this.message, this.status);

  /// 서버 오류 코드(too_short, match_failed, consent_required …) 또는 앱이 붙인 network.
  final String code;
  final String message;

  /// HTTP 상태. 연결 자체가 안 됐으면 0.
  final int status;

  bool get isNetwork => status == 0;

  /// 다시 보내도 결과가 같은 오류(기록 자체의 문제). 이런 기록은 사용자에게 지울지 묻는다.
  bool get isPermanent => const {'too_short', 'match_failed', 'invalid_request', 'payload_too_large', 'invalid_gpx'}
      .contains(code);

  @override
  String toString() => '$message ($code)';
}

class UploadResult {
  UploadResult(this.tripId, this.report, {this.startedAt});
  final String? tripId;
  final Report report;
  final String? startedAt; // 저장된 주행 시작 시각(서버 12/6 추가 필드. 예전 서버는 보내지 않는다)
}

class TripDetail {
  TripDetail(this.tripId, this.startedAt, this.report, this.reportVersions);
  final String tripId;
  final String? startedAt;
  final Report? report;
  final List<String> reportVersions; // 재분석 이력(엔진 버전)
}

class ApiClient {
  ApiClient({required String baseUrl, required this.authHeaders, http.Client? client})
      : base = baseUrl.trim().replaceAll(RegExp(r'/+$'), ''),
        _http = client ?? http.Client();

  final String base;
  final AuthHeaders authHeaders;
  final http.Client _http;

  // 엔진 v0는 긴 주행에서 수십 초 걸릴 수 있다.
  static const _short = Duration(seconds: 15);
  static const _long = Duration(minutes: 3);

  Uri _u(String path) => Uri.parse('$base$path');

  Future<T> _guard<T>(Future<T> Function() job) async {
    try {
      return await job();
    } on ApiException {
      rethrow;
    } on TimeoutException {
      throw ApiException('network', '서버 응답이 너무 늦어요. 잠시 뒤 다시 시도해 주세요.', 0);
    } on SocketException {
      throw ApiException('network', '서버에 연결하지 못했어요. 인터넷 연결과 서버 주소를 확인해 주세요.', 0);
    } on http.ClientException {
      throw ApiException('network', '서버에 연결하지 못했어요. 인터넷 연결과 서버 주소를 확인해 주세요.', 0);
    } on HandshakeException {
      throw ApiException('network', '서버와 보안 연결(HTTPS)을 맺지 못했어요.', 0);
    } on FormatException {
      throw ApiException('bad_response', '서버 응답을 읽지 못했어요. 서버 주소를 확인해 주세요.', 0);
    } on ArgumentError {
      throw ApiException('bad_url', '서버 주소 형식이 올바르지 않아요.', 0);
    }
  }

  dynamic _decode(http.Response r) {
    final dynamic body = r.bodyBytes.isEmpty ? null : jsonDecode(utf8.decode(r.bodyBytes));
    if (r.statusCode >= 400) {
      final dynamic err = (body is Map && body['error'] is Map) ? body['error'] : null;
      throw ApiException(err?['code']?.toString() ?? 'http_${r.statusCode}',
          err?['message']?.toString() ?? '서버 오류 (${r.statusCode})', r.statusCode);
    }
    return body;
  }

  Future<Map<String, String>> _h({bool json = false}) async =>
      {...await authHeaders(), if (json) 'Content-Type': 'application/json'};

  UploadResult _result(dynamic body) {
    final m = (body as Map).cast<String, dynamic>();
    return UploadResult(m['trip_id']?.toString(), Report.fromJson((m['report'] as Map).cast<String, dynamic>()),
        startedAt: m['started_at']?.toString());
  }

  // ------------------------------------------------------------ 상태
  Future<Map<String, dynamic>> health() => _guard(() async =>
      (_decode(await _http.get(_u('/v1/health')).timeout(_short)) as Map).cast<String, dynamic>());

  // ------------------------------------------------------------ 주행
  /// 궤적(4.2 형식) 업로드 → 맵매칭·리포트·저장.
  Future<UploadResult> uploadTrip(Map<String, dynamic> trip) => _guard(() async => _result(_decode(await _http
      .post(_u('/v1/trips'), headers: await _h(json: true), body: jsonEncode(trip))
      .timeout(_long))));

  Future<UploadResult> uploadGpx(List<int> bytes, String filename) => _guard(() async {
        final req = http.MultipartRequest('POST', _u('/v1/trips/gpx'))
          ..headers.addAll(await _h())
          ..files.add(http.MultipartFile.fromBytes('file', bytes, filename: filename));
        final streamed = await _http.send(req).timeout(_long);
        return _result(_decode(await http.Response.fromStream(streamed)));
      });

  Future<List<TripSummary>> listTrips() => _guard(() async {
        final body = _decode(await _http.get(_u('/v1/trips'), headers: await _h()).timeout(_short)) as Map;
        return [for (final t in (body['trips'] as List? ?? const [])) TripSummary.fromJson((t as Map).cast())];
      });

  Future<TripDetail> getTrip(String id) => _guard(() async {
        final m = (_decode(await _http.get(_u('/v1/trips/${Uri.encodeComponent(id)}'), headers: await _h())
                .timeout(_short)) as Map)
            .cast<String, dynamic>();
        final rep = m['report'];
        return TripDetail(
          id,
          m['started_at']?.toString(),
          rep is Map ? Report.fromJson(rep.cast<String, dynamic>()) : null,
          [for (final r in (m['reports'] as List? ?? const [])) if (r is Map) '${r['engine_version']}'],
        );
      });

  Future<void> deleteTrip(String id) => _guard(() async {
        _decode(await _http.delete(_u('/v1/trips/${Uri.encodeComponent(id)}'), headers: await _h()).timeout(_short));
      });

  /// 저장된 링크열을 현재 엔진으로 다시 분석(모델 교체 시연, P2).
  Future<UploadResult> reanalyze(String id) => _guard(() async => _result(_decode(await _http
      .post(_u('/v1/trips/${Uri.encodeComponent(id)}/reanalyze'), headers: await _h())
      .timeout(_long))));

  // ------------------------------------------------------------ 계정
  Future<void> postConsent(String version) => _guard(() async {
        _decode(await _http
            .post(_u('/v1/me/consent'), headers: await _h(json: true), body: jsonEncode({'version': version}))
            .timeout(_short));
      });

  Future<void> deleteMe() => _guard(() async {
        _decode(await _http.delete(_u('/v1/me'), headers: await _h()).timeout(_short));
      });

  // ------------------------------------------------------------ 지도
  Uri mapUri() => _u('/v1/map');
}
