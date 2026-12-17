// 리포트 JSON(분담계획서 4.3, contracts/report.schema.json)을 화면용 객체로 읽는다.
//
// 앱이 지킬 것:
// - 문장(text)은 서버가 완성해서 보낸다. 앱은 문장을 만들거나 숫자를 계산하지 않는다.
// - 모르는 필드는 무시하고, 값이 없거나 형식이 다른 필드는 null로 두어 화면에서 숨긴다.
// - sections는 0개일 수 있다.
// - 지도에는 원본 JSON(raw)을 그대로 넘긴다(서버 지도 페이지가 같은 계약을 읽는다).

num? _num(dynamic v) => v is num ? v : null;
int? _int(dynamic v) => v is num ? v.round() : null;
String? _str(dynamic v) => v?.toString();
List<dynamic> _list(dynamic v) => v is List ? v : const [];
Map<String, dynamic> _map(dynamic v) => v is Map ? v.cast<String, dynamic>() : const {};

class Report {
  Report._({
    required this.raw,
    required this.schemaVersion,
    required this.engineVersion,
    required this.generatedAt,
    required this.summary,
    required this.sections,
    required this.notices,
  });

  factory Report.fromJson(Map<String, dynamic> j) => Report._(
        raw: j,
        schemaVersion: _int(j['schema_version']),
        engineVersion: _str(j['engine_version']),
        generatedAt: _str(j['generated_at']),
        summary: ReportSummary.fromJson(_map(j['summary'])),
        sections: [
          for (final s in _list(j['sections']))
            if (s is Map) ReportSection.fromJson(s.cast<String, dynamic>()),
        ],
        notices: [for (final n in _list(j['notices'])) n.toString()],
      );

  final Map<String, dynamic> raw;
  final int? schemaVersion;
  final String? engineVersion;
  final String? generatedAt;
  final ReportSummary summary;
  final List<ReportSection> sections;
  final List<String> notices;

  ReportSection? sectionById(String id) {
    for (final s in sections) {
      if (s.id == id) return s;
    }
    return null;
  }
}

class RoadMix {
  RoadMix(this.name, this.km);
  final String name;
  final num? km;
}

class ReportSummary {
  ReportSummary._({this.distanceKm, this.durationMin, this.nLinks, this.headline, required this.roadMix});

  factory ReportSummary.fromJson(Map<String, dynamic> j) => ReportSummary._(
        distanceKm: _num(j['distance_km']),
        durationMin: _int(j['duration_min']),
        nLinks: _int(j['n_links']),
        headline: _str(j['headline']),
        roadMix: [
          for (final r in _list(j['road_mix']))
            if (r is Map && r['name'] != null) RoadMix(r['name'].toString(), _num(r['km'])),
        ],
      );

  final num? distanceKm;
  final int? durationMin;
  final int? nLinks;
  final String? headline;
  final List<RoadMix> roadMix;
}

class ReportBadge {
  ReportBadge(this.code, this.label);
  final String? code;
  final String label;
}

class Sentence {
  Sentence(this.kind, this.text);
  final String kind; // risk·type·severity·condition·ice·reason·info, 모르는 값이 올 수 있다
  final String text;
}

class ReportSection {
  ReportSection._({
    required this.id,
    this.rank,
    this.title,
    this.road,
    this.lengthM,
    required this.badges,
    required this.sentences,
  });

  factory ReportSection.fromJson(Map<String, dynamic> j) => ReportSection._(
        id: _str(j['id']) ?? '',
        rank: _int(j['rank']),
        title: _str(j['title']),
        road: _str(j['road']),
        lengthM: _num(j['length_m']),
        badges: [
          for (final b in _list(j['badges']))
            if (b is Map && b['label'] != null) ReportBadge(_str(b['code']), b['label'].toString()),
        ],
        sentences: [
          for (final x in _list(j['sentences']))
            if (x is Map && x['text'] != null) Sentence(_str(x['kind']) ?? '', x['text'].toString()),
        ],
      );

  final String id;
  final int? rank;
  final String? title;
  final String? road;
  final num? lengthM;
  final List<ReportBadge> badges;
  final List<Sentence> sentences;
}

/// GET /v1/trips 의 한 줄.
class TripSummary {
  TripSummary._({required this.tripId, this.startedAt, this.distanceM, this.nSections, this.engineVersion});

  factory TripSummary.fromJson(Map<String, dynamic> j) => TripSummary._(
        tripId: _str(j['trip_id']) ?? '',
        startedAt: _str(j['started_at']),
        distanceM: _num(j['distance_m']),
        nSections: _int(j['n_sections']),
        engineVersion: _str(j['engine_version']),
      );

  final String tripId;
  final String? startedAt;
  final num? distanceM;
  final int? nSections;
  final String? engineVersion;
}
