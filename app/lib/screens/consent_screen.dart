// 위치정보 수집·이용 동의(계획서 v10 5.5, 분담계획서 7.3). 동의 전에는 기록하지 않는다.
// 문구를 바꾸면 settings.dart의 kConsentVersion을 올린다 → 모든 사용자에게 이 화면이 다시 뜬다.
// 문구는 실제 서버 동작과 맞아야 한다: 원본 좌표는 맵매칭 직후 버리고, 링크열·시각·거리·리포트만 저장한다.
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/settings.dart';

class ConsentItem {
  const ConsentItem(this.icon, this.title, this.lines);
  final IconData icon;
  final String title;
  final List<String> lines;
}

const kConsentItems = [
  ConsentItem(Icons.flag_outlined, '수집 목적', ['주행한 경로가 지나간 도로 구간을 찾아 사고 위험 리포트를 만들기 위해서예요.']),
  ConsentItem(Icons.my_location, '수집 항목', ['주행 중 GPS 위치(위도·경도), 측정 시각, 속도, 진행 방향, 위치 정확도']),
  ConsentItem(Icons.timer_outlined, '수집 시점', [
    '"주행 시작"을 누른 뒤부터 "주행 종료"를 누를 때까지만 기록해요.',
    '기록하는 동안에는 휴대폰 상단에 알림이 계속 떠 있어요.',
  ]),
  ConsentItem(Icons.shield_outlined, '처리와 보관', [
    '서버는 받은 위치를 도로 구간으로 바꾼 직후 원본 위치를 지우고 저장하지 않아요.',
    '서버에 저장되는 것은 지나간 도로 구간 번호 목록, 주행 시작·종료 시각, 거리, 리포트예요.',
    '휴대폰에는 서버로 보내기 전까지만 임시로 보관하고, 보내면 바로 지워요.',
  ]),
  ConsentItem(Icons.delete_outline, '보관 기간과 삭제', [
    '주행 기록이나 계정을 삭제할 때까지 보관해요.',
    '"내 주행"에서 주행별로, "설정"에서 계정과 모든 기록을 언제든 지울 수 있어요.',
  ]),
  ConsentItem(Icons.do_not_disturb_on_outlined, '동의 거부', ['동의하지 않을 수 있어요. 다만 동의하지 않으면 주행 기록 기능을 쓸 수 없어요.']),
];

class ConsentBody extends StatelessWidget {
  const ConsentBody({super.key});

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      for (final it in kConsentItems)
        Padding(
          padding: const EdgeInsets.only(bottom: 16),
          child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Icon(it.icon, color: cs.primary),
            const SizedBox(width: 12),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(it.title, style: tt.titleSmall),
                const SizedBox(height: 2),
                for (final l in it.lines) Text(l, style: tt.bodyMedium),
              ]),
            ),
          ]),
        ),
    ]);
  }
}

class ConsentScreen extends StatefulWidget {
  const ConsentScreen({super.key});

  @override
  State<ConsentScreen> createState() => _ConsentScreenState();
}

class _ConsentScreenState extends State<ConsentScreen> {
  bool _checked = false;

  Future<void> _agree() async {
    final s = context.read<AppSettings>();
    await s.giveConsent();
    // 서버 기록은 가능하면 바로 보낸다. 실패해도 업로드 직전에 다시 보낸다(uploader.dart).
    try {
      await s.api().postConsent(kConsentVersion);
      await s.markConsentSynced();
    } catch (_) {}
  }

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      body: SafeArea(
        child: Column(children: [
          Expanded(
            child: ListView(
              padding: const EdgeInsets.fromLTRB(24, 32, 24, 16),
              children: [
                Text('내 경로 도로 위험 리포트', style: tt.headlineSmall?.copyWith(fontWeight: FontWeight.w700)),
                const SizedBox(height: 8),
                Text('운전한 길에서 사고 위험이 높게 추정되는 구간을 알려 드려요. 시작하기 전에 위치정보 수집·이용에 동의해 주세요.',
                    style: tt.bodyMedium),
                const SizedBox(height: 24),
                Text('위치정보 수집·이용 동의', style: tt.titleMedium),
                const SizedBox(height: 12),
                const ConsentBody(),
                Text('동의 문구 버전 $kConsentVersion', style: tt.bodySmall),
              ],
            ),
          ),
          // 아래 영역은 목록과 선으로 나누고 배경은 화면과 같게 둔다(12/6: 회색 배경 줄이 버튼처럼 보이던 것 정리).
          Material(   // DecoratedBox가 아닌 Material: 체크 줄의 누름 효과가 이 위에 그려진다
            color: cs.surface,
            shape: Border(top: BorderSide(color: cs.outlineVariant)),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
              child: Column(children: [
                CheckboxListTile(
                  value: _checked,
                  onChanged: (v) => setState(() => _checked = v ?? false),
                  controlAffinity: ListTileControlAffinity.leading,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 8),
                  tileColor: Colors.transparent,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                    side: BorderSide(color: _checked ? cs.primary : cs.outlineVariant, width: _checked ? 1.5 : 1),
                  ),
                  title: Text('위 내용을 확인했고 위치정보 수집·이용에 동의해요.', style: tt.bodyLarge),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  height: 52,
                  child: FilledButton(onPressed: _checked ? _agree : null, child: const Text('동의하고 시작하기')),
                ),
                if (!_checked)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text('위 동의에 체크하면 시작할 수 있어요.', style: tt.bodySmall?.copyWith(color: cs.outline)),
                  ),
              ]),
            ),
          ),
        ]),
      ),
    );
  }
}
