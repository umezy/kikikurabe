# 困ったとき

## 議事録づくり

| 起きたこと | すること |
|---|---|
| 処理が遅い・急ぐ | `meeting process` に `--quick`（突き合わせを 1 つに。1 時間の会議で 20 分ほど）。突き合わせをやめるなら、設定の `[models]` に `cross_check = []` |
| 「答えがまだありません」「読めない答えがあります」 | 挙がった依頼だけ答えを書き直し、もう一度 `meeting minutes`。どうしても読めない区間は `--force` で飛ばす（その区間は直さない） |
| 途中から作り直したい | `meeting minutes 会議フォルダ --restart`（音声認識のままの文字から始め直す） |
| Gemini メモを後から渡したい | `meeting names 会議フォルダ --gemini メモ.txt`、そのあと `meeting minutes 会議フォルダ --gemini メモ.txt --restart` |
| 1 つの話者に何人かの発言が混ざっている | 発言ごとに `meeting names 会議フォルダ --set "00:12:34=名前"`（`transcript.md` の時刻）。右を空にすると「話者不明」 |
| 名前が違う人に付いた | `--set "いまの名前=正しい名前"` で付け直す。保存された声も直る |

## PC まわり

- **ターミナルから動かしたらモデルを取り直し始めた。** `%USERPROFILE%\.kikikurabe\models` にモデルがあるか確かめる（`meeting config` で場所が出る）。環境変数 `KIKIKURABE_MODELS` が残っていれば消す。
- **画面の資料と「話している人」が読めない。** 日本語 OCR が入っていない。[準備](setup.md) の手順で入れる。
- **録音の開始時刻がずれる。** ffmpeg（ffprobe）が入っていない。入っていないと、ファイルの更新時刻から推し量る。
- **文字化けする。** `meeting` の出力は UTF-8。自分で Python のスクリプトを `python -I` で動かすと `PYTHONIOENCODING` が効かないので、`-X utf8` を付ける。
