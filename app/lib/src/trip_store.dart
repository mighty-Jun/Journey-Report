// 기기 안의 임시 궤적 보관.
//
// - active/ : 기록 중인 주행. 점을 몇 초마다 파일에 덧붙여, 앱이 강제 종료돼도 기록을 되살릴 수 있다.
// - pending/: 기록이 끝났지만 아직 서버에 보내지 못한 주행(업로드 형식 4.2 그대로).
//
// 원본 최소 보관(분담계획서 4.2·7.3): 업로드에 성공하면 해당 파일을 바로 지운다.
// 이 폴더는 앱 전용 저장소(getApplicationSupportDirectory)라 다른 앱이 읽을 수 없다.
import 'dart:convert';
import 'dart:io';

import 'format.dart';

class PendingTrip {
  PendingTrip(this.id, this.startedAt, this.nPoints);
  final String id;
  final DateTime? startedAt;
  final int nPoints;
}

class RecoveredTrip {
  RecoveredTrip(this.startedAt, this.points);
  final DateTime startedAt;
  final List<Map<String, dynamic>> points;
}

class TripStore {
  TripStore(this.root);

  final Directory root;

  Directory get _active => Directory('${root.path}/active');
  Directory get _pending => Directory('${root.path}/pending');
  File get _activeMeta => File('${_active.path}/meta.json');
  File get _activePoints => File('${_active.path}/points.jsonl');

  // ------------------------------------------------------------ 기록 중
  Future<void> startActive(DateTime startedAt) async {
    await clearActive();
    await _active.create(recursive: true);
    await _activeMeta.writeAsString(jsonEncode({'started_at': startedAt.toIso8601String()}), flush: true);
  }

  Future<void> appendPoints(List<Map<String, dynamic>> pts) async {
    if (pts.isEmpty) return;
    final buf = StringBuffer();
    for (final p in pts) {
      buf.writeln(jsonEncode(p));
    }
    await _activePoints.writeAsString(buf.toString(), mode: FileMode.append, flush: true);
  }

  /// 지난번에 끝내지 못한 기록(앱 강제 종료 등). 없으면 null.
  Future<RecoveredTrip?> readActive() async {
    if (!await _activeMeta.exists()) return null;
    try {
      final meta = jsonDecode(await _activeMeta.readAsString()) as Map;
      final started = DateTime.parse(meta['started_at'] as String);
      final pts = <Map<String, dynamic>>[];
      if (await _activePoints.exists()) {
        for (final line in await _activePoints.readAsLines()) {
          if (line.trim().isEmpty) continue;
          try {
            pts.add((jsonDecode(line) as Map).cast<String, dynamic>());
          } on FormatException {
            // 강제 종료로 마지막 줄이 잘렸을 수 있다 → 그 줄만 버린다
          }
        }
      }
      return RecoveredTrip(started, pts);
    } catch (_) {
      return null;
    }
  }

  Future<void> clearActive() async {
    if (await _active.exists()) await _active.delete(recursive: true);
  }

  // ------------------------------------------------------------ 보내기 대기
  /// 끝난 주행을 업로드 형식으로 저장하고 id를 돌려준다.
  Future<String> savePending({
    required DateTime startedAt,
    required DateTime endedAt,
    required List<Map<String, dynamic>> points,
    String source = 'app',
  }) async {
    await _pending.create(recursive: true);
    final id = startedAt.millisecondsSinceEpoch.toString();
    final body = {
      'started_at': isoWithOffset(startedAt),
      'ended_at': isoWithOffset(endedAt),
      'source': source,
      'points': points,
    };
    final tmp = File('${_pending.path}/$id.json.tmp');
    await tmp.writeAsString(jsonEncode(body), flush: true);
    await tmp.rename('${_pending.path}/$id.json'); // 다 쓴 뒤에만 보이게
    return id;
  }

  Future<List<PendingTrip>> listPending() async {
    if (!await _pending.exists()) return [];
    final out = <PendingTrip>[];
    await for (final f in _pending.list()) {
      if (f is! File || !f.path.endsWith('.json')) continue;
      final id = f.uri.pathSegments.last.replaceAll('.json', '');
      try {
        final m = jsonDecode(await f.readAsString()) as Map;
        out.add(PendingTrip(id, DateTime.tryParse('${m['started_at']}'), (m['points'] as List).length));
      } catch (_) {
        out.add(PendingTrip(id, null, 0)); // 깨진 파일도 목록에 보여 줘서 지울 수 있게
      }
    }
    out.sort((a, b) => b.id.compareTo(a.id));
    return out;
  }

  Future<Map<String, dynamic>> readPending(String id) async =>
      (jsonDecode(await File('${_pending.path}/$id.json').readAsString()) as Map).cast<String, dynamic>();

  Future<void> deletePending(String id) async {
    final f = File('${_pending.path}/$id.json');
    if (await f.exists()) await f.delete();
  }

  /// 계정 삭제 때: 기기에 남은 궤적 전부 지우기.
  Future<void> deleteAll() async {
    await clearActive();
    if (await _pending.exists()) await _pending.delete(recursive: true);
  }
}
