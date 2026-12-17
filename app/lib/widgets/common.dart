// 여러 화면이 함께 쓰는 위젯.
import 'package:material_ui/material_ui.dart';

import '../src/api.dart';
import '../src/report.dart';

/// 문장 kind → 아이콘. kind는 아이콘을 고르는 데만 쓰고, 모르는 kind는 기본 아이콘(분담계획서 4.3).
IconData kindIcon(String kind) => switch (kind) {
      'risk' => Icons.warning_amber_rounded,
      'type' => Icons.car_crash_outlined,
      'severity' => Icons.local_hospital_outlined,
      'condition' => Icons.cloud_outlined,
      'ice' => Icons.ac_unit,
      'reason' => Icons.lightbulb_outline,
      'info' => Icons.info_outline,
      _ => Icons.notes,
    };

/// 지도 페이지(server/static/map.html)와 같은 색: 사고 건수로 드러나지 않는 구간은 보라, 보행자 사고 주의 구간은 주황,
/// 나머지는 빨강.
const kRiskRed = Color(0xFFD7301F);
const kHiddenPurple = Color(0xFF6A3D9A);
const kPedOrange = Color(0xFFE66101);

Color badgeColor(String? code) => switch (code) {
      'not_designated' => kHiddenPurple,
      'pedestrian' => kPedOrange,
      _ => kRiskRed,
    };

Color sectionColor(ReportSection s) => s.badges.any((b) => b.code == 'not_designated')
    ? kHiddenPurple
    : s.badges.any((b) => b.code == 'pedestrian')
        ? kPedOrange
        : kRiskRed;

class RankBadge extends StatelessWidget {
  const RankBadge({super.key, required this.section, this.size = 32});
  final ReportSection section;
  final double size;

  @override
  Widget build(BuildContext context) => Container(
        width: size,
        height: size,
        alignment: Alignment.center,
        decoration: BoxDecoration(color: sectionColor(section), shape: BoxShape.circle),
        child: Text('${section.rank ?? '-'}',
            style: TextStyle(color: Colors.white, fontWeight: FontWeight.w700, fontSize: size * 0.45)),
      );
}

class SentenceRow extends StatelessWidget {
  const SentenceRow({super.key, required this.sentence, this.dense = false});
  final Sentence sentence;
  final bool dense;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Padding(
      padding: EdgeInsets.symmetric(vertical: dense ? 3 : 6),
      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Icon(kindIcon(sentence.kind), size: dense ? 18 : 22, color: cs.primary),
        const SizedBox(width: 10),
        Expanded(child: Text(sentence.text, style: dense ? null : Theme.of(context).textTheme.bodyLarge)),
      ]),
    );
  }
}

class BadgeChips extends StatelessWidget {
  const BadgeChips({super.key, required this.badges});
  final List<ReportBadge> badges;

  @override
  Widget build(BuildContext context) {
    if (badges.isEmpty) return const SizedBox.shrink();
    return Wrap(spacing: 6, runSpacing: 4, children: [
      for (final b in badges)
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
          decoration: BoxDecoration(
            color: badgeColor(b.code).withValues(alpha: 0.12),
            borderRadius: BorderRadius.circular(12),
          ),
          child: Text(b.label,
              style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                  color: badgeColor(b.code))),
        ),
    ]);
  }
}

/// 불러오기 실패 화면(다시 시도 버튼 포함).
class ErrorView extends StatelessWidget {
  const ErrorView({super.key, required this.message, this.onRetry});
  final String message;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) => Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Icon(Icons.cloud_off, size: 48, color: Theme.of(context).colorScheme.outline),
            const SizedBox(height: 12),
            Text(message, textAlign: TextAlign.center),
            if (onRetry != null) ...[
              const SizedBox(height: 16),
              FilledButton.tonal(onPressed: onRetry, child: const Text('다시 시도')),
            ],
          ]),
        ),
      );
}

String errorText(Object e) => e is ApiException ? e.message : '알 수 없는 오류가 났어요.';

void showSnack(BuildContext context, String text) {
  ScaffoldMessenger.of(context)
    ..hideCurrentSnackBar()
    ..showSnackBar(SnackBar(content: Text(text)));
}

/// 오래 걸리는 작업 동안 닫을 수 없는 진행 창을 띄운다.
Future<T> withProgress<T>(BuildContext context, String label, Future<T> Function() job) async {
  final nav = Navigator.of(context, rootNavigator: true);
  showDialog<void>(
    context: context,
    barrierDismissible: false,
    builder: (_) => PopScope(
      canPop: false,
      child: AlertDialog(
        content: Row(children: [
          const SizedBox(width: 28, height: 28, child: CircularProgressIndicator(strokeWidth: 3)),
          const SizedBox(width: 20),
          Expanded(child: Text(label)),
        ]),
      ),
    ),
  );
  try {
    return await job();
  } finally {
    nav.pop();
  }
}

Future<bool> confirm(BuildContext context,
    {required String title, required String body, required String ok, bool destructive = false}) async {
  final r = await showDialog<bool>(
    context: context,
    builder: (c) => AlertDialog(
      title: Text(title),
      content: Text(body),
      actions: [
        TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('취소')),
        FilledButton(
          style: destructive ? FilledButton.styleFrom(backgroundColor: Theme.of(c).colorScheme.error) : null,
          onPressed: () => Navigator.pop(c, true),
          child: Text(ok),
        ),
      ],
    ),
  );
  return r ?? false;
}
