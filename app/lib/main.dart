// Journey 앱 — 내 경로 도로 위험 리포트
//
// 흐름: (로그인) → 동의 → 주행 기록(GPS 1초 간격) → 서버 업로드(POST /v1/trips) → 리포트·지도 표시 → 내 주행 이력
// 계약: 업로드 형식·리포트 JSON은 docs/plan/서버앱_분담계획.md 4절과 contracts/를 따른다.
//       앱은 서버가 보낸 문장을 그대로 보여 주고 숫자·문장을 만들지 않는다.
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';
import 'package:provider/provider.dart';

import 'screens/consent_screen.dart';
import 'screens/history_screen.dart';
import 'screens/login_screen.dart';
import 'screens/record_screen.dart';
import 'screens/settings_screen.dart';
import 'src/auth.dart';
import 'src/recorder.dart';
import 'src/settings.dart';
import 'src/trip_store.dart';
import 'src/uploader.dart';
import 'widgets/common.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final settings = await AppSettings.load();
  final auth = await AuthService.load();
  final dir = await getApplicationSupportDirectory();
  runApp(JourneyApp(
    settings: settings,
    auth: auth,
    store: TripStore(Directory('${dir.path}/trips')),
    source: GeolocatorSource(),
  ));
}

class JourneyApp extends StatelessWidget {
  JourneyApp({super.key, required this.settings, required this.auth, required this.store, required this.source}) {
    settings.auth = auth; // 서버 호출에 로그인 토큰을 붙인다(로그인을 안 쓰는 빌드면 개발 모드 헤더)
  }

  final AppSettings settings;
  final AuthService auth;
  final TripStore store;
  final LocationSource source;

  @override
  Widget build(BuildContext context) {
    return MultiProvider(
      providers: [
        ChangeNotifierProvider.value(value: settings),
        ChangeNotifierProvider.value(value: auth),
        Provider.value(value: store),
        ChangeNotifierProvider(create: (_) => TripRecorder(source: source, store: store)),
        ChangeNotifierProvider(create: (_) => TripUploader(store: store, settings: settings)),
      ],
      child: MaterialApp(
        title: 'Journey',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(colorSchemeSeed: const Color(0xFF2F5BD3), useMaterial3: true),
        // 로그인 빌드: 로그인 → 동의 → 홈. 개발 모드 빌드(FIREBASE_API_KEY 없음): 동의 → 홈.
        home: Consumer2<AuthService, AppSettings>(
          builder: (_, a, s, _) => a.enabled && !a.signedIn
              ? const LoginScreen()
              : (s.hasConsent ? const HomeShell() : const ConsentScreen()),
        ),
      ),
    );
  }
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> with WidgetsBindingObserver {
  int _tab = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) => _startup());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  /// 앱 시작 때: 강제 종료로 끝내지 못한 기록을 되살리고, 보내지 못한 주행을 조용히 다시 보낸다.
  Future<void> _startup() async {
    final rec = context.read<TripRecorder>();
    final up = context.read<TripUploader>();
    final recovered = await rec.recoverInterrupted();
    if (recovered != null && mounted) {
      showSnack(context, '끝내지 못한 지난 주행 기록(위치 ${recovered.nPoints}개)을 저장했어요.');
    }
    await _retry(up);
  }

  Future<void> _retry(TripUploader up) async {
    final n = await up.retryAll();
    if (n > 0 && mounted) showSnack(context, '보내지 못했던 주행 $n건을 보냈어요. "내 주행"에서 확인하세요.');
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // 다시 앱으로 돌아왔을 때 연결이 살아났을 수 있다.
    if (state == AppLifecycleState.resumed) {
      final up = context.read<TripUploader>();
      if (!up.anyBusy && up.pending.isNotEmpty && !context.read<TripRecorder>().isRecording) _retry(up);
    }
  }

  @override
  Widget build(BuildContext context) {
    final recording = context.select<TripRecorder, bool>((r) => r.isRecording);
    return Scaffold(
      body: IndexedStack(index: _tab, children: const [RecordScreen(), HistoryScreen(), SettingsScreen()]),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _tab,
        onDestinationSelected: (i) => setState(() => _tab = i),
        destinations: [
          NavigationDestination(
            icon: recording
                ? const Icon(Icons.fiber_manual_record, color: kRiskRed)
                : const Icon(Icons.directions_car_outlined),
            selectedIcon: recording
                ? const Icon(Icons.fiber_manual_record, color: kRiskRed)
                : const Icon(Icons.directions_car),
            label: '주행 기록',
          ),
          const NavigationDestination(icon: Icon(Icons.history), label: '내 주행'),
          const NavigationDestination(icon: Icon(Icons.settings_outlined), selectedIcon: Icon(Icons.settings), label: '설정'),
        ],
      ),
    );
  }
}
