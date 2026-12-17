// 보내기 대기 중인 주행을 서버로 올린다. 실패하면 파일을 남겨 두고 나중에 다시 보낸다.
//
// - 성공: 기기의 궤적 파일을 바로 지운다(원본 최소 보관).
// - 연결 실패: 남겨 둔다. 앱을 다시 열거나 "다시 보내기"를 누르면 재전송한다.
// - consent_required: 이 기기에서 동의를 받았는데 서버에 기록이 없으면(개발 서버 재시작 등) 동의 기록을 보내고 한 번 더 시도한다.
// - too_short·match_failed 등 기록 자체의 문제: 다시 보내도 같으므로 사용자에게 지울지 묻는다.
import 'package:flutter/foundation.dart';

import 'api.dart';
import 'settings.dart';
import 'trip_store.dart';

class UploadOutcome {
  UploadOutcome.ok(this.result) : error = null;
  UploadOutcome.failed(this.error) : result = null;
  final UploadResult? result;
  final ApiException? error;
  bool get ok => result != null;
}

class TripUploader extends ChangeNotifier {
  TripUploader({required this.store, required this.settings});

  final TripStore store;
  final AppSettings settings;

  List<PendingTrip> _pending = const [];
  List<PendingTrip> get pending => _pending;

  final Set<String> _busy = {};
  bool isBusy(String id) => _busy.contains(id);
  bool get anyBusy => _busy.isNotEmpty;

  /// 서버에 새 주행이 생긴 횟수. 이력 화면이 이 값이 바뀌면 목록을 다시 불러온다.
  int uploadsDone = 0;

  /// 마지막 실패(id → 오류). 목록 화면에 이유를 보여 준다.
  final Map<String, ApiException> lastErrors = {};

  Future<void> refresh() async {
    _pending = await store.listPending();
    lastErrors.removeWhere((id, _) => !_pending.any((p) => p.id == id));
    notifyListeners();
  }

  Future<void> _ensureConsentSynced(ApiClient api) async {
    if (!settings.hasConsent || settings.consentSynced) return;
    await api.postConsent(kConsentVersion);
    await settings.markConsentSynced();
  }

  Future<UploadOutcome> upload(String id) async {
    if (_busy.contains(id)) return UploadOutcome.failed(ApiException('busy', '이미 보내는 중이에요.', 0));
    _busy.add(id);
    notifyListeners();
    try {
      final api = settings.api();
      final body = await store.readPending(id);
      UploadResult res;
      try {
        await _ensureConsentSynced(api);
        res = await api.uploadTrip(body);
      } on ApiException catch (e) {
        if (e.code != 'consent_required' || !settings.hasConsent) rethrow;
        await api.postConsent(kConsentVersion);
        await settings.markConsentSynced();
        res = await api.uploadTrip(body);
      }
      await store.deletePending(id);
      lastErrors.remove(id);
      uploadsDone++;
      return UploadOutcome.ok(res);
    } on ApiException catch (e) {
      lastErrors[id] = e;
      return UploadOutcome.failed(e);
    } catch (e) {
      final err = ApiException('local', '기기에 저장된 기록을 읽지 못했어요.', 0);
      lastErrors[id] = err;
      return UploadOutcome.failed(err);
    } finally {
      _busy.remove(id);
      await refresh();
    }
  }

  /// 대기 중인 것 모두 조용히 다시 보내기(앱 시작·화면 복귀 때). 성공 건수를 돌려준다.
  Future<int> retryAll() async {
    await refresh();
    var n = 0;
    for (final p in List.of(_pending)) {
      final last = lastErrors[p.id];
      if (last != null && last.isPermanent) continue; // 사용자가 지울지 정할 때까지 두기
      final out = await upload(p.id);
      if (out.ok) n++;
      if (out.error?.isNetwork ?? false) break; // 연결이 안 되면 나머지도 안 된다
    }
    return n;
  }

  Future<void> discard(String id) async {
    await store.deletePending(id);
    lastErrors.remove(id);
    await refresh();
  }

  /// GPX 파일 업로드(시연·검증 보조, 기기에 저장하지 않는다).
  Future<UploadResult> uploadGpx(List<int> bytes, String filename) async {
    final api = settings.api();
    UploadResult res;
    try {
      await _ensureConsentSynced(api);
      res = await api.uploadGpx(bytes, filename);
    } on ApiException catch (e) {
      if (e.code != 'consent_required' || !settings.hasConsent) rethrow;
      await api.postConsent(kConsentVersion);
      await settings.markConsentSynced();
      res = await api.uploadGpx(bytes, filename);
    }
    uploadsDone++;
    notifyListeners();
    return res;
  }
}
