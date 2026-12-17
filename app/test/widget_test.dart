// 화면 시험: 동의 → 홈, 리포트·주의 구간 상세, 빈 리포트.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:journey_app/main.dart';
import 'package:journey_app/screens/report_screen.dart';
import 'package:journey_app/src/auth.dart';
import 'package:journey_app/src/report.dart';
import 'package:journey_app/src/settings.dart';
import 'package:journey_app/src/trip_store.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'recorder_test.dart' show FakeSource;
import 'report_test.dart' show loadContractExample;

final _client = MockClient((req) async => http.Response.bytes(
    utf8.encode(jsonEncode(req.url.path == '/v1/trips' ? {'trips': []} : {})), 200,
    headers: {'content-type': 'application/json'}));

Widget _wrap(AppSettings s, Widget child) =>
    ChangeNotifierProvider.value(value: s, child: MaterialApp(home: child));

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  testWidgets('동의 전에는 동의 화면, 동의하면 주행 기록 화면', (tester) async {
    final settings = await AppSettings.load(client: _client);
    final auth = await AuthService.load(client: _client, apiKey: ''); // 로그인을 쓰지 않는 개발 모드 빌드
    final store = TripStore(Directory.systemTemp.createTempSync('journey_w'));
    await tester.pumpWidget(JourneyApp(settings: settings, auth: auth, store: store, source: FakeSource()));

    expect(find.text('위치정보 수집·이용 동의'), findsOneWidget);
    final agree = find.widgetWithText(FilledButton, '동의하고 시작하기');
    expect(tester.widget<FilledButton>(agree).onPressed, isNull); // 체크 전에는 누를 수 없다

    await tester.tap(find.byType(CheckboxListTile));
    await tester.pump();
    await tester.tap(agree);
    await tester.pump();
    await tester.pump();

    expect(settings.hasConsent, isTrue);
    expect(find.text('주행 시작'), findsOneWidget);
    expect(find.text('내 주행'), findsWidgets);

    await tester.pumpWidget(const SizedBox()); // 화면 정리(주기 타이머 해제)
  });

  testWidgets('리포트: 요약·주의 구간 카드 → 상세에서 모든 문장', (tester) async {
    final settings = await AppSettings.load(client: _client);
    final report = Report.fromJson(loadContractExample());
    await tester.pumpWidget(_wrap(settings, ReportScreen(report: report, tripId: 't1')));

    expect(find.text(report.summary.headline!), findsOneWidget);
    expect(find.text('주의 구간 2곳'), findsWidgets);
    expect(find.text('○○동 부근'), findsOneWidget);
    expect(find.text('사고 건수로는 드러나지 않음'), findsOneWidget);
    expect(find.text('특별·광역시도 7.9km'), findsOneWidget); // 도로 구성 막대 범례
    expect(find.textContaining('외 3개 안내'), findsOneWidget); // 카드에는 문장 2개만

    await tester.tap(find.text('○○동 부근'));
    await tester.pumpAndSettle();
    for (final x in report.sections.first.sentences) {
      expect(find.text(x.text), findsOneWidget); // 서버 문장 그대로
    }
    expect(find.text('지도에서 이 구간 보기'), findsOneWidget);
  });

  testWidgets('주의 구간이 없으면 안내 문구, 값이 없는 필드는 숨김', (tester) async {
    final settings = await AppSettings.load(client: _client);
    final report = Report.fromJson({
      'schema_version': 1,
      'engine_version': 'fake',
      'summary': {'distance_km': 3.1, 'headline': '이번 경로에는 주의 구간이 없어요.'},
      'sections': [],
    });
    await tester.pumpWidget(_wrap(settings, ReportScreen(report: report)));
    expect(find.text('이번 경로에는 주의 구간이 없어요.'), findsNWidgets(2)); // 헤드라인 + 빈 목록 카드
    expect(find.textContaining('분'), findsNothing); // duration_min 없음 → 숨김
    expect(find.byType(PopupMenuButton<String>), findsNothing); // 저장 안 된 리포트(미리보기 등)는 삭제 메뉴 없음
  });
}
