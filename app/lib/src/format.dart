// 날짜·시간 표시와 서버로 보내는 시각 문자열.
//
// 서버(pydantic)는 오프셋이 붙은 ISO 8601을 받는다. Dart의 toIso8601String()은 현지 시각에 오프셋을 붙이지 않아
// 서버에서 시간대가 없는 값이 되므로, 여기서 "+09:00"을 직접 붙인다.

String _two(int v) => v.toString().padLeft(2, '0');

/// 2026-11-30T08:10:00+09:00 형식(현지 시간대 오프셋 포함).
String isoWithOffset(DateTime t) {
  final l = t.toLocal();
  final off = l.timeZoneOffset;
  final sign = off.isNegative ? '-' : '+';
  final oh = _two(off.inHours.abs());
  final om = _two(off.inMinutes.abs() % 60);
  return '${l.year.toString().padLeft(4, '0')}-${_two(l.month)}-${_two(l.day)}'
      'T${_two(l.hour)}:${_two(l.minute)}:${_two(l.second)}$sign$oh:$om';
}

const _weekdays = ['월', '화', '수', '목', '금', '토', '일'];

/// 11월 30일 (일) 08:10
String formatDateTime(DateTime t) {
  final l = t.toLocal();
  return '${l.month}월 ${l.day}일 (${_weekdays[l.weekday - 1]}) ${_two(l.hour)}:${_two(l.minute)}';
}

/// 서버가 보낸 ISO 문자열을 표시용으로. 읽지 못하면 원문 그대로.
String formatIso(String? iso) {
  if (iso == null || iso.isEmpty) return '';
  final t = DateTime.tryParse(iso);
  return t == null ? iso : formatDateTime(t);
}

/// 경과 시간: 12:03, 1:02:03
String formatElapsed(Duration d) {
  final h = d.inHours;
  final m = d.inMinutes % 60;
  final s = d.inSeconds % 60;
  return h > 0 ? '$h:${_two(m)}:${_two(s)}' : '${_two(m)}:${_two(s)}';
}

/// 1234.5 m → "1.2 km", 640 m → "640 m"
String formatMeters(num meters) =>
    meters >= 1000 ? '${(meters / 1000).toStringAsFixed(1)} km' : '${meters.round()} m';
