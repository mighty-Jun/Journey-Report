// 주행 기록 화면: 시작·종료, 기록 상태, 보내지 못한 주행, GPX 파일 올리기.
//
// 안전: 운전 중 조작을 요구하지 않는다(계획서 v10 3.4 — 운전 중 알림·길 안내 없음).
// 출발 전에 "주행 시작", 도착 후에 "주행 종료"만 누르면 된다.
import 'dart:async';

import 'package:file_picker/file_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/api.dart';
import '../src/format.dart';
import '../src/recorder.dart';
import '../src/uploader.dart';
import '../widgets/common.dart';
import 'report_screen.dart';

class RecordScreen extends StatefulWidget {
  const RecordScreen({super.key});

  @override
  State<RecordScreen> createState() => _RecordScreenState();
}

class _RecordScreenState extends State<RecordScreen> {
  Timer? _tick; // 경과 시간 표시용
  late final TripRecorder _rec = context.read<TripRecorder>();

  @override
  void initState() {
    super.initState();
    _tick = Timer.periodic(const Duration(seconds: 1), (_) {
      if (mounted && _rec.isRecording) setState(() {});
    });
    _rec.addListener(_onRecorder);
  }

  @override
  void dispose() {
    _tick?.cancel();
    _rec.removeListener(_onRecorder);
    super.dispose();
  }

  // 한도 도달로 기록이 저절로 끝난 경우
  void _onRecorder() {
    final auto = _rec.autoStopped;
    if (auto != null && mounted) {
      _rec.autoStopped = null;
      if (auto.pendingId != null) _upload(auto.pendingId!, auto: true);
    }
  }

  Future<void> _start() async {
    final err = await context.read<TripRecorder>().start();
    if (err != null && mounted) {
      await showDialog<void>(
        context: context,
        builder: (c) => AlertDialog(
          title: const Text('기록을 시작하지 못했어요'),
          content: Text(err),
          actions: [TextButton(onPressed: () => Navigator.pop(c), child: const Text('확인'))],
        ),
      );
    }
  }

  Future<void> _stop() async {
    final ok = await confirm(context,
        title: '주행을 끝낼까요?', body: '기록을 서버로 보내 경로 리포트를 만들어요.', ok: '주행 종료');
    if (!ok || !mounted) return;
    final r = await context.read<TripRecorder>().stop();
    if (!mounted) return;
    if (r.pendingId == null) {
      showSnack(context, r.discardedReason ?? '저장하지 않았어요.');
      return;
    }
    await _upload(r.pendingId!);
  }

  Future<void> _upload(String id, {bool auto = false}) async {
    final up = context.read<TripUploader>();
    final out = await withProgress(
        context, auto ? '기록 한도(12시간)에 도달해 주행을 끝냈어요. 리포트를 만들고 있어요…' : '리포트를 만들고 있어요…', () => up.upload(id));
    if (!mounted) return;
    if (out.ok) {
      await Navigator.push(
          context,
          MaterialPageRoute(
              builder: (_) => ReportScreen(report: out.result!.report, tripId: out.result!.tripId, title: '방금 주행')));
    } else {
      await _explainFailure(id, out.error!);
    }
  }

  Future<void> _explainFailure(String id, ApiException e) async {
    if (e.isPermanent) {
      final del = await confirm(context,
          title: '리포트를 만들지 못했어요',
          body: '${e.message}\n\n이 기록은 다시 보내도 같은 결과가 나와요. 휴대폰에서 지울까요?',
          ok: '지우기',
          destructive: true);
      if (del && mounted) await context.read<TripUploader>().discard(id);
    } else {
      showSnack(context, '${e.message} 기록은 휴대폰에 남아 있어요. 연결되면 "보내기"를 눌러 주세요.');
    }
  }

  Future<void> _uploadGpx() async {
    final files = await FilePicker.pickFiles(type: FileType.any);
    if (files.isEmpty || !mounted) return; // 사용자가 취소
    final f = files.first;
    if (!f.name.toLowerCase().endsWith('.gpx')) {
      showSnack(context, 'GPX 파일(.gpx)을 골라 주세요.');
      return;
    }
    final up = context.read<TripUploader>();
    try {
      final bytes = await f.readAsBytes();
      if (!mounted) return;
      final res = await withProgress(context, '${f.name} 분석 중…', () => up.uploadGpx(bytes, f.name));
      if (!mounted) return;
      await Navigator.push(context,
          // 제목은 파일 이름 대신 주행 일시(GPX의 첫 시각, 없으면 서버가 정한 시각 = 내 주행 목록과 같은 값)
          MaterialPageRoute(builder: (_) => ReportScreen(
              report: res.report, tripId: res.tripId, title: res.startedAt != null ? formatIso(res.startedAt) : '경로 리포트')));
    } catch (e) {
      if (mounted) showSnack(context, errorText(e));
    }
  }

  @override
  Widget build(BuildContext context) {
    final rec = context.watch<TripRecorder>();
    final up = context.watch<TripUploader>();
    return Scaffold(
      appBar: AppBar(title: const Text('주행 기록')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          rec.state == RecorderState.idle ? _IdleCard(onStart: _start) : _RecordingCard(rec: rec, onStop: _stop),
          if (up.pending.isNotEmpty) ...[
            const SizedBox(height: 16),
            _PendingCard(
              uploader: up,
              onSend: (id) => _upload(id),
              onDiscard: (id) async {
                final ok = await confirm(context,
                    title: '보내지 않고 지울까요?', body: '이 주행 기록이 휴대폰에서 지워지고 리포트를 만들 수 없어요.', ok: '지우기', destructive: true);
                if (ok) await up.discard(id);
              },
            ),
          ],
          const SizedBox(height: 24),
          OutlinedButton.icon(
            onPressed: rec.state == RecorderState.idle ? _uploadGpx : null,
            icon: const Icon(Icons.upload_file),
            label: const Text('GPX 파일로 올리기'),
          ),
          const SizedBox(height: 6),
          Text('다른 기록 앱으로 남긴 주행(GPX)도 리포트로 볼 수 있어요.',
              textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
        ],
      ),
    );
  }
}

class _IdleCard extends StatelessWidget {
  const _IdleCard({required this.onStart});
  final VoidCallback onStart;

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 28, 20, 24),
        child: Column(children: [
          Icon(Icons.directions_car_filled_outlined, size: 56, color: cs.primary),
          const SizedBox(height: 12),
          Text('출발 전에 눌러 주세요', style: tt.titleLarge),
          const SizedBox(height: 6),
          Text('도착해서 "주행 종료"를 누르면 지나온 길의 도로 위험 리포트를 보여 드려요.',
              textAlign: TextAlign.center, style: tt.bodyMedium),
          const SizedBox(height: 20),
          SizedBox(
            width: double.infinity,
            height: 56,
            child: FilledButton.icon(
              onPressed: onStart,
              icon: const Icon(Icons.play_arrow_rounded, size: 28),
              label: const Text('주행 시작', style: TextStyle(fontSize: 18)),
            ),
          ),
          const SizedBox(height: 12),
          Text('운전 중에는 앱을 조작하지 마세요. 휴대폰은 거치대에 두면 GPS가 더 잘 잡혀요.',
              textAlign: TextAlign.center, style: tt.bodySmall?.copyWith(color: cs.outline)),
        ]),
      ),
    );
  }
}

class _RecordingCard extends StatelessWidget {
  const _RecordingCard({required this.rec, required this.onStop});
  final TripRecorder rec;
  final VoidCallback onStop;

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    final last = rec.lastPoint;
    final stopping = rec.state == RecorderState.stopping;
    // 기록 중임은 빨간 테두리·점·글자로만 알린다. 반투명 빨강을 카드 바탕에 겹치면 탁한 분홍 회색이 됐다(11/30).
    return Card(
      color: cs.surface,
      elevation: 0,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16), side: BorderSide(color: cs.error, width: 2)),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 24, 20, 20),
        child: Column(children: [
          Row(mainAxisAlignment: MainAxisAlignment.center, children: [
            const _BlinkDot(),
            const SizedBox(width: 8),
            Text(stopping ? '저장하는 중' : '기록 중', style: tt.titleMedium?.copyWith(color: cs.error)),
          ]),
          const SizedBox(height: 8),
          Text(formatElapsed(rec.elapsed),
              style: tt.displayMedium?.copyWith(fontFeatures: const [FontFeature.tabularFigures()])),
          const SizedBox(height: 4),
          Text([
            '위치 ${rec.pointCount}개',
            if (last?.acc != null) '정확도 ±${last!.acc!.round()}m',
            if (last?.spd != null) '${(last!.spd! * 3.6).round()} km/h',
          ].join(' · ')),
          if (rec.pointCount == 0 && rec.streamError == null)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text('GPS 신호를 찾는 중이에요…', style: tt.bodySmall),
            ),
          if (rec.streamError != null)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(rec.streamError!, style: tt.bodySmall?.copyWith(color: cs.error)),
            ),
          const SizedBox(height: 20),
          SizedBox(
            width: double.infinity,
            height: 56,
            child: FilledButton.icon(
              style: FilledButton.styleFrom(backgroundColor: cs.error, foregroundColor: cs.onError),
              onPressed: stopping ? null : onStop,
              icon: const Icon(Icons.stop_rounded, size: 28),
              label: const Text('주행 종료', style: TextStyle(fontSize: 18)),
            ),
          ),
          const SizedBox(height: 12),
          Text('화면을 끄거나 다른 앱을 써도 상단 알림이 떠 있는 동안 계속 기록돼요.',
              textAlign: TextAlign.center, style: tt.bodySmall),
        ]),
      ),
    );
  }
}

class _BlinkDot extends StatefulWidget {
  const _BlinkDot();

  @override
  State<_BlinkDot> createState() => _BlinkDotState();
}

class _BlinkDotState extends State<_BlinkDot> with SingleTickerProviderStateMixin {
  late final AnimationController _c =
      AnimationController(vsync: this, duration: const Duration(milliseconds: 900))..repeat(reverse: true);

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => FadeTransition(
        opacity: Tween(begin: 0.25, end: 1.0).animate(_c),
        child: Container(
          width: 12,
          height: 12,
          decoration: BoxDecoration(color: Theme.of(context).colorScheme.error, shape: BoxShape.circle),
        ),
      );
}

class _PendingCard extends StatelessWidget {
  const _PendingCard({required this.uploader, required this.onSend, required this.onDiscard});
  final TripUploader uploader;
  final void Function(String id) onSend;
  final void Function(String id) onDiscard;

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 14, 8, 8),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Icon(Icons.cloud_upload_outlined, color: cs.tertiary),
            const SizedBox(width: 8),
            Text('보내지 못한 주행 ${uploader.pending.length}건', style: tt.titleMedium),
          ]),
          const SizedBox(height: 4),
          Text('휴대폰에 임시로 보관 중이에요. 보내면 바로 지워져요.', style: tt.bodySmall),
          for (final p in uploader.pending)
            ListTile(
              contentPadding: EdgeInsets.zero,
              title: Text(p.startedAt == null ? '읽을 수 없는 기록' : formatDateTime(p.startedAt!)),
              subtitle: Text(uploader.lastErrors[p.id]?.message ?? '위치 ${p.nPoints}개'),
              trailing: uploader.isBusy(p.id)
                  ? const SizedBox(width: 24, height: 24, child: CircularProgressIndicator(strokeWidth: 2))
                  : Row(mainAxisSize: MainAxisSize.min, children: [
                      IconButton(
                          tooltip: '지우기', icon: const Icon(Icons.delete_outline), onPressed: () => onDiscard(p.id)),
                      FilledButton.tonal(onPressed: () => onSend(p.id), child: const Text('보내기')),
                    ]),
            ),
        ]),
      ),
    );
  }
}
