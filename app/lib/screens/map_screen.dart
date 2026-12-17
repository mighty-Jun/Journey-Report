// 지도 화면: 서버의 지도 페이지(/v1/map)를 WebView로 열고 리포트 JSON을 넘긴다(분담계획서 7.4).
// 지도 키를 앱 설치 파일에 넣지 않기 위해 지도는 서버 페이지가 그린다. 앱은 구간 칩과 상세 연결만 한다.
import 'dart:convert';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:webview_flutter/webview_flutter.dart';

import '../src/report.dart';
import '../src/settings.dart';
import '../widgets/common.dart';
import 'report_screen.dart';

class MapScreen extends StatefulWidget {
  const MapScreen({super.key, required this.report, this.focusSectionId});
  final Report report;
  final String? focusSectionId;

  @override
  State<MapScreen> createState() => _MapScreenState();
}

class _MapScreenState extends State<MapScreen> {
  late final WebViewController _c;
  bool _loading = true;
  String? _error;

  @override
  void initState() {
    super.initState();
    final uri = context.read<AppSettings>().api().mapUri();
    _c = WebViewController()
      ..setJavaScriptMode(JavaScriptMode.unrestricted)
      // 지도 페이지가 보내는 메시지: {"type":"rendered","n_sections":2}, {"type":"section","id":"s1"}
      ..addJavaScriptChannel('JourneyBridge', onMessageReceived: _onMessage)
      ..setNavigationDelegate(NavigationDelegate(
        onPageFinished: (_) => _c.runJavaScript('renderReport(${jsonEncode(widget.report.raw)})'),
        onWebResourceError: (e) {
          if (e.isForMainFrame ?? true) setState(() => _error = '지도를 불러오지 못했어요. 서버 연결을 확인해 주세요.');
        },
      ))
      ..loadRequest(uri);
  }

  void _onMessage(JavaScriptMessage m) {
    final Map msg;
    try {
      msg = jsonDecode(m.message) as Map;
    } on FormatException {
      return;
    }
    if (msg['type'] == 'rendered') {
      setState(() => _loading = false);
      if (widget.focusSectionId != null) _focus(widget.focusSectionId!);
    } else if (msg['type'] == 'section') {
      final s = widget.report.sectionById('${msg['id']}');
      if (s != null) _showSheet(s);
    }
  }

  void _focus(String id) => _c.runJavaScript('focusSection(${jsonEncode(id)})');

  void _showSheet(ReportSection s) {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (c) => Padding(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
        child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            RankBadge(section: s),
            const SizedBox(width: 10),
            Expanded(child: Text(s.title ?? '', style: Theme.of(c).textTheme.titleMedium)),
          ]),
          const SizedBox(height: 8),
          BadgeChips(badges: s.badges),
          for (final x in s.sentences.take(2)) SentenceRow(sentence: x, dense: true),
          const SizedBox(height: 8),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(
              onPressed: () {
                Navigator.pop(c);
                Navigator.push(context,
                    MaterialPageRoute(builder: (_) => SectionScreen(report: widget.report, section: s)));
              },
              child: const Text('자세히 보기'),
            ),
          ),
        ]),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final sections = widget.report.sections;
    return Scaffold(
      appBar: AppBar(title: const Text('지도')),
      body: Column(children: [
        Expanded(
          child: Stack(children: [
            WebViewWidget(controller: _c),
            if (_loading && _error == null) const LinearProgressIndicator(),
            if (_error != null) Container(color: Theme.of(context).colorScheme.surface, child: ErrorView(message: _error!)),
          ]),
        ),
        if (sections.isNotEmpty)
          SafeArea(
            top: false,
            child: SizedBox(
              height: 56,
              child: ListView(
                scrollDirection: Axis.horizontal,
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 8),
                children: [
                  for (final s in sections)
                    Padding(
                      padding: const EdgeInsets.only(right: 6),
                      child: ActionChip(
                        avatar: RankBadge(section: s, size: 22),
                        label: Text(s.title ?? ''),
                        onPressed: () => _focus(s.id),
                      ),
                    ),
                ],
              ),
            ),
          ),
      ]),
    );
  }
}
