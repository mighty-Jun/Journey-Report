// 로그인·가입 (Firebase 이메일/비밀번호, src/auth.dart). 로그인 빌드에서 로그아웃 상태일 때 첫 화면.
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/auth.dart';
import '../src/settings.dart';
import '../widgets/common.dart';

class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});

  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  final _email = TextEditingController();
  final _password = TextEditingController();
  final _password2 = TextEditingController();
  bool _signUp = false;
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    _email.dispose();
    _password.dispose();
    _password2.dispose();
    super.dispose();
  }

  String? _check() {
    final e = _email.text.trim();
    if (!RegExp(r'^[^@\s]+@[^@\s]+\.[^@\s]+$').hasMatch(e)) return '이메일 형식이 올바르지 않아요.';
    if (_password.text.length < 6) return '비밀번호는 6자 이상이어야 해요.';
    if (_signUp && _password.text != _password2.text) return '비밀번호가 서로 달라요.';
    return null;
  }

  Future<void> _submit() async {
    final bad = _check();
    if (bad != null) {
      setState(() => _error = bad);
      return;
    }
    final auth = context.read<AuthService>();
    final settings = context.read<AppSettings>();
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      if (_signUp) {
        await auth.signUp(_email.text, _password.text);
      } else {
        await auth.signIn(_email.text, _password.text);
      }
      await settings.resetConsentSync(); // 이 계정의 동의 기록을 서버에 다시 보낸다
    } on AuthException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _reset() async {
    final e = _email.text.trim();
    if (e.isEmpty) {
      setState(() => _error = '비밀번호를 다시 정할 이메일을 먼저 적어 주세요.');
      return;
    }
    try {
      await context.read<AuthService>().sendPasswordReset(e);
      if (mounted) showSnack(context, '비밀번호 재설정 메일을 보냈어요. 메일함을 확인해 주세요.');
    } on AuthException catch (x) {
      if (mounted) setState(() => _error = x.message);
    }
  }

  @override
  Widget build(BuildContext context) {
    final tt = Theme.of(context).textTheme;
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(24),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 420),
              child: AutofillGroup(
                child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                  Icon(Icons.route, size: 56, color: cs.primary),
                  const SizedBox(height: 12),
                  Text('Journey', style: tt.headlineMedium, textAlign: TextAlign.center),
                  const SizedBox(height: 4),
                  Text('내 경로 도로 위험 리포트', style: tt.bodyMedium, textAlign: TextAlign.center),
                  const SizedBox(height: 32),
                  TextField(
                    controller: _email,
                    keyboardType: TextInputType.emailAddress,
                    autofillHints: const [AutofillHints.email],
                    textInputAction: TextInputAction.next,
                    enabled: !_busy,
                    decoration: const InputDecoration(labelText: '이메일', border: OutlineInputBorder()),
                  ),
                  const SizedBox(height: 12),
                  TextField(
                    controller: _password,
                    obscureText: true,
                    autofillHints: [_signUp ? AutofillHints.newPassword : AutofillHints.password],
                    textInputAction: _signUp ? TextInputAction.next : TextInputAction.done,
                    onSubmitted: (_) => _signUp ? null : _submit(),
                    enabled: !_busy,
                    decoration: const InputDecoration(labelText: '비밀번호', border: OutlineInputBorder()),
                  ),
                  if (_signUp) ...[
                    const SizedBox(height: 12),
                    TextField(
                      controller: _password2,
                      obscureText: true,
                      textInputAction: TextInputAction.done,
                      onSubmitted: (_) => _submit(),
                      enabled: !_busy,
                      decoration: const InputDecoration(labelText: '비밀번호 확인', border: OutlineInputBorder()),
                    ),
                  ],
                  if (_error != null) ...[
                    const SizedBox(height: 12),
                    Text(_error!, style: tt.bodyMedium?.copyWith(color: cs.error)),
                  ],
                  const SizedBox(height: 20),
                  FilledButton(
                    onPressed: _busy ? null : _submit,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(vertical: 6),
                      child: _busy
                          ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2))
                          : Text(_signUp ? '가입하고 시작하기' : '로그인', style: const TextStyle(fontSize: 16)),
                    ),
                  ),
                  const SizedBox(height: 8),
                  TextButton(
                    onPressed: _busy
                        ? null
                        : () => setState(() {
                              _signUp = !_signUp;
                              _error = null;
                            }),
                    child: Text(_signUp ? '이미 계정이 있어요 · 로그인' : '처음이에요 · 계정 만들기'),
                  ),
                  if (!_signUp)
                    TextButton(onPressed: _busy ? null : _reset, child: const Text('비밀번호를 잊었어요')),
                  const SizedBox(height: 16),
                  Text('주행 기록과 리포트는 로그인한 계정에만 보여요.', style: tt.bodySmall, textAlign: TextAlign.center),
                ]),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
