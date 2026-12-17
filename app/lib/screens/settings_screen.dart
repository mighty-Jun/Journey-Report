// 설정: 서버 주소·상태, 계정(로그인 정보·로그아웃 또는 개발용 사용자 ID), 위치정보 동의 확인·철회, 계정과 모든 기록 삭제.
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/auth.dart';
import '../src/format.dart';
import '../src/recorder.dart';
import '../src/settings.dart';
import '../src/trip_store.dart';
import '../src/uploader.dart';
import '../widgets/common.dart';
import 'consent_screen.dart';

class SettingsScreen extends StatelessWidget {
  const SettingsScreen({super.key});

  Future<String?> _editText(BuildContext context,
      {required String title, required String initial, String? help, TextInputType? type}) {
    final c = TextEditingController(text: initial);
    return showDialog<String>(
      context: context,
      builder: (d) => AlertDialog(
        title: Text(title),
        content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          TextField(controller: c, autofocus: true, keyboardType: type, decoration: const InputDecoration(isDense: true)),
          if (help != null) ...[const SizedBox(height: 8), Text(help, style: Theme.of(d).textTheme.bodySmall)],
        ]),
        actions: [
          TextButton(onPressed: () => Navigator.pop(d), child: const Text('취소')),
          FilledButton(onPressed: () => Navigator.pop(d, c.text.trim()), child: const Text('저장')),
        ],
      ),
    );
  }

  Future<void> _health(BuildContext context) async {
    final api = context.read<AppSettings>().api();
    try {
      final h = await withProgress(context, '서버 상태 확인 중…', api.health);
      if (!context.mounted) return;
      await showDialog<void>(
        context: context,
        builder: (d) => AlertDialog(
          title: const Text('서버 연결됨'),
          content: Text([
            '엔진: ${h['engine_version']}',
            '도로망: ${h['network_version']}',
            '인증 방식: ${h['auth_mode']}',
            '저장소: ${h['storage']}',
          ].join('\n')),
          actions: [TextButton(onPressed: () => Navigator.pop(d), child: const Text('확인'))],
        ),
      );
    } catch (e) {
      if (context.mounted) showSnack(context, errorText(e));
    }
  }

  Future<void> _withdraw(BuildContext context) async {
    if (context.read<TripRecorder>().isRecording) {
      showSnack(context, '주행 기록 중에는 동의를 철회할 수 없어요. 먼저 주행을 끝내 주세요.');
      return;
    }
    final ok = await confirm(context,
        title: '동의를 철회할까요?',
        body: '이 기기에서 주행 기록을 더 이상 할 수 없게 돼요. 이미 저장된 주행 기록은 남아 있으니, 지우려면 "계정과 모든 기록 삭제"를 이용해 주세요.',
        ok: '철회');
    if (ok && context.mounted) await context.read<AppSettings>().withdrawConsent();
  }

  /// 로그아웃. 기기에 남은 보내지 못한 기록은 이 계정의 것이므로 함께 지운다(다음 사람 계정으로 올라가면 안 된다).
  /// 동의도 계정마다 받으므로 기기의 동의 표시를 지운다.
  Future<void> _signOut(BuildContext context) async {
    if (context.read<TripRecorder>().isRecording) {
      showSnack(context, '주행 기록 중에는 로그아웃할 수 없어요. 먼저 주행을 끝내 주세요.');
      return;
    }
    final uploader = context.read<TripUploader>();
    final n = uploader.pending.length;
    final ok = await confirm(context,
        title: '로그아웃할까요?',
        body: n > 0 ? '휴대폰에 남아 있는 보내지 못한 주행 $n건이 지워져요. 서버에 저장된 기록은 그대로예요.' : '서버에 저장된 기록은 그대로예요.',
        ok: '로그아웃');
    if (!ok || !context.mounted) return;
    final settings = context.read<AppSettings>();
    final auth = context.read<AuthService>();
    await context.read<TripStore>().deleteAll();
    await uploader.refresh();
    await settings.withdrawConsent();
    await auth.signOut();
  }

  Future<void> _deleteAccount(BuildContext context) async {
    if (context.read<TripRecorder>().isRecording) {
      showSnack(context, '주행 기록 중에는 삭제할 수 없어요. 먼저 주행을 끝내 주세요.');
      return;
    }
    final ok = await confirm(context,
        title: '계정과 모든 기록을 삭제할까요?',
        body: '서버의 모든 주행 기록과 리포트, 휴대폰에 남은 보내지 못한 기록이 지워지고 되돌릴 수 없어요.',
        ok: '모두 삭제',
        destructive: true);
    if (!ok || !context.mounted) return;
    final settings = context.read<AppSettings>();
    final auth = context.read<AuthService>();
    final store = context.read<TripStore>();
    final uploader = context.read<TripUploader>();
    try {
      await withProgress(context, '삭제하고 있어요…', () async {
        await settings.api().deleteMe();
        await store.deleteAll();
        await uploader.refresh();
      });
    } catch (e) {
      if (context.mounted) showSnack(context, '${errorText(e)} 서버 기록을 지우지 못해 아무것도 삭제하지 않았어요.');
      return;
    }
    // 서버 기록은 지워졌다. 로그인 빌드면 Firebase 계정도 지운다(로그인한 지 오래되면 Firebase가 거절한다).
    String? note;
    if (auth.enabled && auth.signedIn) {
      try {
        await auth.deleteAccount();
      } on AuthException catch (e) {
        note = '주행 기록은 모두 지웠어요. 다만 로그인 계정은 지우지 못했어요(${e.message}).';
        await auth.signOut();
      }
    }
    await settings.withdrawConsent(); // 로그인(또는 동의) 화면으로 돌아간다
    if (note != null && context.mounted) showSnack(context, note);
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<AppSettings>();
    final auth = context.watch<AuthService>();
    final tt = Theme.of(context).textTheme;
    Widget header(String t) => Padding(
          padding: const EdgeInsets.fromLTRB(16, 20, 16, 4),
          child: Text(t, style: tt.labelLarge?.copyWith(color: Theme.of(context).colorScheme.primary)),
        );
    return Scaffold(
      appBar: AppBar(title: const Text('설정')),
      body: ListView(children: [
        header('서버'),
        ListTile(
          leading: const Icon(Icons.dns_outlined),
          title: const Text('서버 주소'),
          subtitle: Text(s.serverUrl),
          onTap: () async {
            final v = await _editText(context,
                title: '서버 주소',
                initial: s.serverUrl,
                type: TextInputType.url,
                help: '에뮬레이터: http://10.0.2.2:8000\n실제 폰: HTTPS 터널 주소(https://○○○.trycloudflare.com)');
            if (v != null && v.isNotEmpty) await s.setServerUrl(v);
          },
        ),
        ListTile(
          leading: const Icon(Icons.health_and_safety_outlined),
          title: const Text('서버 상태 확인'),
          onTap: () => _health(context),
        ),
        if (auth.enabled) ...[
          header('계정'),
          ListTile(
            leading: const Icon(Icons.account_circle_outlined),
            title: Text(auth.email ?? '로그인됨'),
            subtitle: const Text('이 계정의 주행 기록만 보여요.'),
          ),
          ListTile(
            leading: const Icon(Icons.logout),
            title: const Text('로그아웃'),
            onTap: () => _signOut(context),
          ),
        ] else ...[
          header('계정 (개발 모드)'),
          ListTile(
            leading: const Icon(Icons.badge_outlined),
            title: const Text('개발용 사용자 ID'),
            subtitle: Text('${s.devUser}\n로그인을 쓰지 않는 빌드에서 개발 서버가 내 기록을 구분하는 값이에요.'),
            isThreeLine: true,
            onTap: () async {
              final v = await _editText(context, title: '개발용 사용자 ID', initial: s.devUser);
              if (v != null && v.isNotEmpty) await s.setDevUser(v);
            },
          ),
        ],
        header('개인정보'),
        ListTile(
          leading: const Icon(Icons.privacy_tip_outlined),
          title: const Text('위치정보 수집·이용 동의'),
          subtitle: Text(
              '버전 ${s.consentVersion ?? '-'}${s.consentAt != null ? ' · ${formatDateTime(s.consentAt!)} 동의' : ''}'),
          onTap: () => Navigator.push(
            context,
            MaterialPageRoute(
              builder: (_) => Scaffold(
                appBar: AppBar(title: const Text('위치정보 수집·이용 동의')),
                body: const SingleChildScrollView(padding: EdgeInsets.all(20), child: ConsentBody()),
              ),
            ),
          ),
        ),
        ListTile(
          leading: const Icon(Icons.undo),
          title: const Text('동의 철회'),
          onTap: () => _withdraw(context),
        ),
        ListTile(
          leading: Icon(Icons.delete_forever_outlined, color: Theme.of(context).colorScheme.error),
          title: Text('계정과 모든 기록 삭제', style: TextStyle(color: Theme.of(context).colorScheme.error)),
          onTap: () => _deleteAccount(context),
        ),
        header('정보'),
        const ListTile(
          leading: Icon(Icons.info_outline),
          title: Text('Journey 0.1.0'),
          subtitle: Text('2020~2025년 공공 사고 통계(TAAS)와 표준노드링크로 추정한 결과예요. 교통량은 반영하지 않았어요.'),
        ),
      ]),
    );
  }
}
