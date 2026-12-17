# 앱

주행을 기록해 서버로 보내고 리포트와 지도를 보여 주는 Flutter(Android) 앱입니다.

```powershell
cd app
flutter pub get
flutter test
flutter run
```

기본 서버 주소는 에뮬레이터에서 본 개발 PC(`http://10.0.2.2:8000`)입니다. 앱의 설정 화면에서 바꿀 수 있습니다.

로그인을 켜려면 `--dart-define=FIREBASE_API_KEY=<웹 API 키>`를 붙여 빌드합니다. 키가 없으면 로그인 없이 개발 모드로 동작합니다.

암호화하지 않은 HTTP는 디버그 빌드에서만 허용됩니다.
