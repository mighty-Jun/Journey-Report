// 내 주행 이력: 목록(GET /v1/trips) → 누르면 리포트(GET /v1/trips/{id}), 밀어서 삭제(DELETE).
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/format.dart';
import '../src/report.dart';
import '../src/settings.dart';
import '../src/uploader.dart';
import '../widgets/common.dart';
import 'report_screen.dart';

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<TripSummary>? _trips;
  String? _error;
  bool _loading = false;
  String? _key;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    // 새 주행이 올라가면(업로드·GPX) 목록을 다시 불러온다. 서버 주소·사용자가 바뀌어도 다시 불러온다.
    final n = context.watch<TripUploader>().uploadsDone;
    final s = context.watch<AppSettings>();
    final key = '$n|${s.serverUrl}|${s.devUser}';
    if (key != _key) {
      _key = key;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _load();
      });
    }
  }

  Future<void> _load() async {
    if (_loading) return;
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final trips = await context.read<AppSettings>().api().listTrips();
      if (mounted) setState(() => _trips = trips);
    } catch (e) {
      if (mounted) setState(() => _error = errorText(e));
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _open(TripSummary t) async {
    final api = context.read<AppSettings>().api();
    try {
      final d = await withProgress(context, '리포트를 불러오고 있어요…', () => api.getTrip(t.tripId));
      if (!mounted) return;
      if (d.report == null) {
        showSnack(context, '이 주행에는 리포트가 없어요.');
        return;
      }
      final r = await Navigator.push<ReportExit>(
          context,
          MaterialPageRoute(
              builder: (_) => ReportScreen(report: d.report!, tripId: t.tripId, title: formatIso(t.startedAt))));
      if (r == ReportExit.deleted) _load();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e));
    }
  }

  Future<bool> _delete(TripSummary t) async {
    final ok = await confirm(context,
        title: '이 주행을 지울까요?', body: '${formatIso(t.startedAt)} 주행과 리포트가 삭제되고 되돌릴 수 없어요.', ok: '삭제', destructive: true);
    if (!ok || !mounted) return false;
    try {
      await context.read<AppSettings>().api().deleteTrip(t.tripId);
      if (mounted) setState(() => _trips?.removeWhere((x) => x.tripId == t.tripId));
      return true;
    } catch (e) {
      if (mounted) showSnack(context, errorText(e));
      return false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final trips = _trips;
    Widget body;
    if (trips == null && _error != null) {
      body = ErrorView(message: _error!, onRetry: _load);
    } else if (trips == null) {
      body = const Center(child: CircularProgressIndicator());
    } else if (trips.isEmpty) {
      body = RefreshIndicator(
        onRefresh: _load,
        child: ListView(children: const [
          SizedBox(height: 120),
          Icon(Icons.route_outlined, size: 56),
          SizedBox(height: 12),
          Center(child: Text('아직 주행 기록이 없어요.')),
          SizedBox(height: 4),
          Center(child: Text('"주행 기록" 탭에서 주행을 시작해 보세요.')),
        ]),
      );
    } else {
      body = RefreshIndicator(
        onRefresh: _load,
        child: ListView.separated(
          padding: const EdgeInsets.symmetric(vertical: 8),
          itemCount: trips.length + (_error != null ? 1 : 0),
          separatorBuilder: (_, _) => const Divider(height: 1, indent: 72),
          itemBuilder: (context, i) {
            if (_error != null && i == 0) {
              return MaterialBanner(content: Text(_error!), actions: [TextButton(onPressed: _load, child: const Text('다시 시도'))]);
            }
            final t = trips[i - (_error != null ? 1 : 0)];
            return Dismissible(
              key: ValueKey(t.tripId),
              direction: DismissDirection.endToStart,
              confirmDismiss: (_) => _delete(t),
              background: Container(
                color: Theme.of(context).colorScheme.error,
                alignment: Alignment.centerRight,
                padding: const EdgeInsets.only(right: 24),
                child: Icon(Icons.delete_outline, color: Theme.of(context).colorScheme.onError),
              ),
              child: _TripTile(trip: t, onTap: () => _open(t)),
            );
          },
        ),
      );
    }
    return Scaffold(
      appBar: AppBar(title: const Text('내 주행')),
      body: body,
    );
  }
}

class _TripTile extends StatelessWidget {
  const _TripTile({required this.trip, required this.onTap});
  final TripSummary trip;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final n = trip.nSections ?? 0;
    final cs = Theme.of(context).colorScheme;
    return ListTile(
      onTap: onTap,
      leading: CircleAvatar(
        backgroundColor: n > 0 ? kRiskRed.withValues(alpha: 0.12) : cs.surfaceContainerHighest,
        child: Text('$n', style: TextStyle(fontWeight: FontWeight.w700, color: n > 0 ? kRiskRed : cs.onSurfaceVariant)),
      ),
      title: Text(formatIso(trip.startedAt)),
      subtitle: Text([
        if (trip.distanceM != null) formatMeters(trip.distanceM!),
        n > 0 ? '주의 구간 $n곳' : '주의 구간 없음',
        if (trip.engineVersion != null) '엔진 ${trip.engineVersion}',
      ].join(' · ')),
      trailing: const Icon(Icons.chevron_right),
    );
  }
}
