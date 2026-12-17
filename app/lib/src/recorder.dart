// 주행 기록: GPS 점을 1초 간격으로 받아 업로드 형식(분담계획서 4.2)으로 모은다.
//
// - 점을 솎아내지 않는다(솎아내기는 서버 엔진이 한다).
// - acc·spd·hdg는 엔진 v0가 쓰지 않지만 지금부터 보낸다(개선 엔진이 진행 방향을 쓸 가능성이 크다).
// - 서버는 acc·spd가 음수이거나 hdg가 0~360 밖이면 요청 전체를 거부하므로, 그런 값은 빼고 보낸다.
// - 화면이 꺼지거나 다른 앱으로 전환해도 기록이 끊기지 않도록 상단 알림이 뜨는 포그라운드 서비스로 받는다.
import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:geolocator/geolocator.dart';
import 'package:permission_handler/permission_handler.dart';

import 'trip_store.dart';

/// 서버 한도(MAX_POINTS 기본 43200 = 1초 간격 12시간). 넘으면 기록을 자동으로 끝낸다.
const kMaxPoints = 43200;

class GpsPoint {
  GpsPoint({required this.t, required this.lat, required this.lon, this.acc, this.spd, this.hdg});

  final int t; // Unix 밀리초
  final double lat;
  final double lon;
  final double? acc;
  final double? spd;
  final double? hdg;

  /// 기기 위치 → 업로드용 점. 값이 비정상이면 그 필드만 뺀다.
  factory GpsPoint.fromPosition(Position p) {
    double? ok(double v, {double max = double.infinity}) => (v.isFinite && v >= 0 && v <= max) ? v : null;
    final spd = ok(p.speed);
    // 멈춰 있을 때의 진행 방향은 의미 없는 값이라 보내지 않는다(초속 1m 미만).
    final hdg = (spd != null && spd >= 1.0) ? ok(p.heading, max: 360) : null;
    return GpsPoint(
      t: p.timestamp.millisecondsSinceEpoch,
      lat: p.latitude,
      lon: p.longitude,
      acc: ok(p.accuracy),
      spd: spd,
      hdg: hdg,
    );
  }

  Map<String, dynamic> toJson() => {
        't': t,
        'lat': lat,
        'lon': lon,
        if (acc != null) 'acc': double.parse(acc!.toStringAsFixed(1)),
        if (spd != null) 'spd': double.parse(spd!.toStringAsFixed(2)),
        if (hdg != null) 'hdg': double.parse(hdg!.toStringAsFixed(1)),
      };
}

enum LocationAccess { granted, denied, deniedForever, serviceOff }

/// 위치 공급원. 시험에서는 가짜 공급원으로 바꿔 끼운다.
abstract class LocationSource {
  Future<LocationAccess> ensureAccess();
  Stream<GpsPoint> positions();
}

class GeolocatorSource implements LocationSource {
  @override
  Future<LocationAccess> ensureAccess() async {
    if (!await Geolocator.isLocationServiceEnabled()) return LocationAccess.serviceOff;
    var perm = await Geolocator.checkPermission();
    if (perm == LocationPermission.denied) perm = await Geolocator.requestPermission();
    if (perm == LocationPermission.always || perm == LocationPermission.whileInUse) {
      // Android 13+는 알림 권한이 없으면 기록 중 상단 알림이 보이지 않는다(기록 자체는 된다).
      // 기록 중임을 사용자가 늘 알 수 있게 요청하되, 거부해도 기록은 막지 않는다.
      if (defaultTargetPlatform == TargetPlatform.android) await Permission.notification.request();
    }
    return switch (perm) {
      LocationPermission.always || LocationPermission.whileInUse => LocationAccess.granted,
      LocationPermission.deniedForever => LocationAccess.deniedForever,
      _ => LocationAccess.denied,
    };
  }

  @override
  Stream<GpsPoint> positions() {
    final settings = defaultTargetPlatform == TargetPlatform.android
        ? AndroidSettings(
            accuracy: LocationAccuracy.best,
            distanceFilter: 0,
            intervalDuration: const Duration(seconds: 1),
            foregroundNotificationConfig: const ForegroundNotificationConfig(
              notificationTitle: 'Journey 주행 기록 중',
              notificationText: '경로 리포트를 만들기 위해 위치를 기록하고 있어요. 앱에서 "주행 종료"를 누르면 멈춰요.',
              notificationChannelName: '주행 기록',
              enableWakeLock: true,
              setOngoing: true,
            ),
          )
        : const LocationSettings(accuracy: LocationAccuracy.best, distanceFilter: 0);
    return Geolocator.getPositionStream(locationSettings: settings).map(GpsPoint.fromPosition);
  }
}

enum RecorderState { idle, recording, stopping }

/// stop()의 결과.
class StopResult {
  StopResult.saved(this.pendingId, this.nPoints) : discardedReason = null;
  StopResult.discarded(this.discardedReason, this.nPoints) : pendingId = null;
  final String? pendingId;
  final String? discardedReason;
  final int nPoints;
}

class TripRecorder extends ChangeNotifier {
  TripRecorder({required this.source, required this.store, DateTime Function()? clock})
      : _clock = clock ?? DateTime.now;

  final LocationSource source;
  final TripStore store;
  final DateTime Function() _clock;

  RecorderState _state = RecorderState.idle;
  RecorderState get state => _state;
  bool get isRecording => _state == RecorderState.recording;

  DateTime? _startedAt;
  DateTime? get startedAt => _startedAt;

  final List<Map<String, dynamic>> _points = [];
  int get pointCount => _points.length;

  GpsPoint? _last;
  GpsPoint? get lastPoint => _last;

  String? _streamError;
  String? get streamError => _streamError;

  /// 한도 도달 등으로 기록이 저절로 끝났을 때 화면이 결과를 받아 가도록 둔다.
  StopResult? autoStopped;

  StreamSubscription<GpsPoint>? _sub;
  Timer? _flushTimer;
  int _flushed = 0; // 파일에 이미 쓴 점 수

  Duration get elapsed => _startedAt == null ? Duration.zero : _clock().difference(_startedAt!);

  /// 기록 시작. 실패하면 사용자에게 보여 줄 문장을 돌려준다.
  Future<String?> start() async {
    if (_state != RecorderState.idle) return null;
    final access = await source.ensureAccess();
    switch (access) {
      case LocationAccess.serviceOff:
        return '휴대폰의 위치 서비스(GPS)가 꺼져 있어요. 설정에서 켜 주세요.';
      case LocationAccess.denied:
        return '위치 권한이 필요해요. 권한을 허용해야 주행을 기록할 수 있어요.';
      case LocationAccess.deniedForever:
        return '위치 권한이 거부되어 있어요. 휴대폰 설정 > 앱 > Journey > 권한에서 위치를 허용해 주세요.';
      case LocationAccess.granted:
        break;
    }
    _startedAt = _clock();
    _points.clear();
    _flushed = 0;
    _last = null;
    _streamError = null;
    autoStopped = null;
    await store.startActive(_startedAt!);
    _sub = source.positions().listen(_onPoint, onError: (Object e) {
      _streamError = 'GPS 신호를 받지 못하고 있어요.';
      notifyListeners();
    });
    _flushTimer = Timer.periodic(const Duration(seconds: 5), (_) => _flush());
    _state = RecorderState.recording;
    notifyListeners();
    return null;
  }

  void _onPoint(GpsPoint p) {
    if (_state != RecorderState.recording) return;
    if (_last != null && p.t <= _last!.t) return; // 같은 시각·되감긴 시각은 버린다
    _points.add(p.toJson());
    _last = p;
    _streamError = null;
    notifyListeners();
    if (_points.length >= kMaxPoints) {
      stop().then((r) {
        autoStopped = r;
        notifyListeners();
      });
    }
  }

  Future<void> _flush() async {
    if (_flushed >= _points.length) return;
    final end = _points.length;
    final chunk = _points.sublist(_flushed, end);
    _flushed = end;
    await store.appendPoints(chunk);
  }

  /// 기록 종료 → 보내기 대기 파일로 저장. 점이 너무 적으면 버린다.
  Future<StopResult> stop() async {
    if (_state != RecorderState.recording) return StopResult.discarded('기록 중이 아니에요.', 0);
    _state = RecorderState.stopping;
    notifyListeners();
    await _sub?.cancel();
    _sub = null;
    _flushTimer?.cancel();
    _flushTimer = null;

    final pts = List<Map<String, dynamic>>.of(_points);
    final started = _startedAt!;
    final StopResult result;
    if (pts.length < 2) {
      result = StopResult.discarded('기록된 위치가 너무 적어서 저장하지 않았어요. GPS가 잡히는 곳에서 다시 시도해 주세요.', pts.length);
    } else {
      final id = await store.savePending(startedAt: started, endedAt: _clock(), points: pts);
      result = StopResult.saved(id, pts.length);
    }
    await store.clearActive();
    _points.clear();
    _flushed = 0;
    _startedAt = null;
    _state = RecorderState.idle;
    notifyListeners();
    return result;
  }

  /// 지난번 강제 종료된 기록을 보내기 대기로 옮긴다. 옮길 것이 없으면 null.
  Future<StopResult?> recoverInterrupted() async {
    if (_state != RecorderState.idle) return null;
    final r = await store.readActive();
    if (r == null) return null;
    await store.clearActive();
    if (r.points.length < 2) return null;
    final lastT = r.points.last['t'];
    final ended = lastT is int ? DateTime.fromMillisecondsSinceEpoch(lastT) : r.startedAt;
    final id = await store.savePending(startedAt: r.startedAt, endedAt: ended, points: r.points);
    return StopResult.saved(id, r.points.length);
  }

  @override
  void dispose() {
    _sub?.cancel();
    _flushTimer?.cancel();
    super.dispose();
  }
}
