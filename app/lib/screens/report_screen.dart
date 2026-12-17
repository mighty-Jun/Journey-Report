// 리포트 화면과 주의 구간 상세 화면.
// 문장·배지는 서버가 보낸 그대로 보여 준다. 앱이 하는 계산은 도로 구성 막대의 비율(표시용)뿐이다.
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/format.dart';
import '../src/report.dart';
import '../src/settings.dart';
import '../widgets/common.dart';
import 'map_screen.dart';

/// 이력 화면에 돌려주는 결과.
enum ReportExit { deleted }

class ReportScreen extends StatefulWidget {
  const ReportScreen({super.key, required this.report, this.tripId, this.title});
  final Report report;
  final String? tripId;
  final String? title;

  @override
  State<ReportScreen> createState() => _ReportScreenState();
}

class _ReportScreenState extends State<ReportScreen> {
  late Report _report = widget.report;

  void _openMap({String? focus}) => Navigator.push(
      context, MaterialPageRoute(builder: (_) => MapScreen(report: _report, focusSectionId: focus)));

  void _openSection(ReportSection s) => Navigator.push(
      context, MaterialPageRoute(builder: (_) => SectionScreen(report: _report, section: s)));

  Future<void> _reanalyze() async {
    final api = context.read<AppSettings>().api();
    try {
      final res = await withProgress(context, '현재 엔진으로 다시 분석하고 있어요…', () => api.reanalyze(widget.tripId!));
      if (!mounted) return;
      setState(() => _report = res.report);
      showSnack(context, '다시 분석했어요 (엔진 ${res.report.engineVersion ?? '-'})');
    } catch (e) {
      if (mounted) showSnack(context, errorText(e));
    }
  }

  Future<void> _delete() async {
    final ok = await confirm(context,
        title: '이 주행을 지울까요?', body: '주행 기록과 리포트가 서버에서 삭제되고 되돌릴 수 없어요.', ok: '삭제', destructive: true);
    if (!ok || !mounted) return;
    final api = context.read<AppSettings>().api();
    try {
      await withProgress(context, '삭제하고 있어요…', () => api.deleteTrip(widget.tripId!));
      if (mounted) Navigator.pop(context, ReportExit.deleted);
    } catch (e) {
      if (mounted) showSnack(context, errorText(e));
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = _report;
    return Scaffold(
      appBar: AppBar(
        title: Text(widget.title ?? '경로 리포트'),
        actions: [
          IconButton(tooltip: '지도', icon: const Icon(Icons.map_outlined), onPressed: () => _openMap()),
          if (widget.tripId != null)
            PopupMenuButton<String>(
              onSelected: (v) => v == 'reanalyze' ? _reanalyze() : _delete(),
              itemBuilder: (_) => const [
                PopupMenuItem(value: 'reanalyze', child: Text('현재 엔진으로 다시 분석')),
                PopupMenuItem(value: 'delete', child: Text('이 주행 삭제')),
              ],
            ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 32),
        children: [
          _SummaryCard(report: r),
          const SizedBox(height: 12),
          FilledButton.tonalIcon(
            onPressed: () => _openMap(),
            icon: const Icon(Icons.map_outlined),
            label: const Text('지도에서 경로와 주의 구간 보기'),
          ),
          const SizedBox(height: 20),
          Text('주의 구간 ${r.sections.length}곳', style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          if (r.sections.isEmpty)
            const Card(
              child: ListTile(
                leading: Icon(Icons.check_circle_outline, color: Colors.green),
                title: Text('이번 경로에는 주의 구간이 없어요.'),
              ),
            ),
          for (final s in r.sections) _SectionCard(section: s, onTap: () => _openSection(s)),
          const SizedBox(height: 16),
          for (final n in r.notices)
            Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text('※ $n', style: Theme.of(context).textTheme.bodySmall),
            ),
          Text(
            [
              if (r.engineVersion != null) '엔진 ${r.engineVersion}',
              if (r.generatedAt != null) '생성 ${formatIso(r.generatedAt)}',
            ].join(' · '),
            style: Theme.of(context).textTheme.bodySmall?.copyWith(color: Theme.of(context).colorScheme.outline),
          ),
        ],
      ),
    );
  }
}

class _SummaryCard extends StatelessWidget {
  const _SummaryCard({required this.report});
  final Report report;

  @override
  Widget build(BuildContext context) {
    final s = report.summary;
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    final facts = [
      if (s.distanceKm != null) (Icons.straighten, '${s.distanceKm} km'),
      if (s.durationMin != null) (Icons.schedule, '${s.durationMin}분'), // 미리보기 등 값이 없으면 숨김
      (Icons.flag_outlined, '주의 구간 ${report.sections.length}곳'),
    ];
    return Card(
      color: cs.primaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          if (s.headline != null)
            Text(s.headline!, style: tt.titleMedium?.copyWith(fontWeight: FontWeight.w600, color: cs.onPrimaryContainer)),
          const SizedBox(height: 12),
          Wrap(spacing: 16, runSpacing: 6, children: [
            for (final (icon, text) in facts)
              Row(mainAxisSize: MainAxisSize.min, children: [
                Icon(icon, size: 18, color: cs.onPrimaryContainer),
                const SizedBox(width: 4),
                Text(text, style: TextStyle(color: cs.onPrimaryContainer)),
              ]),
          ]),
          if (s.roadMix.isNotEmpty) ...[
            const SizedBox(height: 14),
            RoadMixBar(mix: s.roadMix),
          ],
        ]),
      ),
    );
  }
}

/// 도로 구성(road_mix)을 길이 비율 막대로 그린다.
class RoadMixBar extends StatelessWidget {
  const RoadMixBar({super.key, required this.mix});
  final List<RoadMix> mix;

  static const _palette = [Color(0xFF3B6FD4), Color(0xFF2CA58D), Color(0xFFF2A541), Color(0xFF8E6CC9), Color(0xFF9AA5B1)];

  @override
  Widget build(BuildContext context) {
    final items = [for (final m in mix) if ((m.km ?? 0) > 0) m];
    if (items.isEmpty) return const SizedBox.shrink();
    final cs = Theme.of(context).colorScheme;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      ClipRRect(
        borderRadius: BorderRadius.circular(6),
        child: SizedBox(
          height: 12,
          child: Row(children: [
            for (var i = 0; i < items.length; i++)
              Expanded(
                flex: ((items[i].km! * 100).round()).clamp(1, 1 << 30),
                child: Container(color: _palette[i % _palette.length]),
              ),
          ]),
        ),
      ),
      const SizedBox(height: 6),
      Wrap(spacing: 12, runSpacing: 2, children: [
        for (var i = 0; i < items.length; i++)
          Row(mainAxisSize: MainAxisSize.min, children: [
            Container(width: 10, height: 10, color: _palette[i % _palette.length]),
            const SizedBox(width: 4),
            Text('${items[i].name} ${items[i].km}km', style: TextStyle(fontSize: 12, color: cs.onPrimaryContainer)),
          ]),
      ]),
    ]);
  }
}

class _SectionCard extends StatelessWidget {
  const _SectionCard({required this.section, required this.onTap});
  final ReportSection section;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final preview = section.sentences.take(2).toList();
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(14, 14, 8, 12),
          child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
            RankBadge(section: section),
            const SizedBox(width: 12),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(section.title ?? '이름 없는 구간', style: tt.titleMedium),
                Text(
                  [if (section.road != null) section.road!, if (section.lengthM != null) '약 ${formatMeters(section.lengthM!)}']
                      .join(' · '),
                  style: tt.bodySmall,
                ),
                const SizedBox(height: 6),
                BadgeChips(badges: section.badges),
                const SizedBox(height: 4),
                for (final x in preview) SentenceRow(sentence: x, dense: true),
                if (section.sentences.length > preview.length)
                  Text('외 ${section.sentences.length - preview.length}개 안내 · 눌러서 자세히',
                      style: tt.bodySmall?.copyWith(color: Theme.of(context).colorScheme.primary)),
              ]),
            ),
            const Icon(Icons.chevron_right),
          ]),
        ),
      ),
    );
  }
}

class SectionScreen extends StatelessWidget {
  const SectionScreen({super.key, required this.report, required this.section});
  final Report report;
  final ReportSection section;

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    return Scaffold(
      appBar: AppBar(title: Text('주의 구간 ${section.rank ?? ''}')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Row(children: [
            RankBadge(section: section, size: 40),
            const SizedBox(width: 12),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(section.title ?? '이름 없는 구간', style: tt.titleLarge),
                Text(
                  [if (section.road != null) section.road!, if (section.lengthM != null) '약 ${formatMeters(section.lengthM!)}']
                      .join(' · '),
                  style: tt.bodyMedium,
                ),
              ]),
            ),
          ]),
          const SizedBox(height: 12),
          BadgeChips(badges: section.badges),
          const Divider(height: 28),
          for (final x in section.sentences) SentenceRow(sentence: x),
          const SizedBox(height: 20),
          FilledButton.tonalIcon(
            onPressed: () => Navigator.push(context,
                MaterialPageRoute(builder: (_) => MapScreen(report: report, focusSectionId: section.id))),
            icon: const Icon(Icons.place_outlined),
            label: const Text('지도에서 이 구간 보기'),
          ),
        ],
      ),
    );
  }
}
