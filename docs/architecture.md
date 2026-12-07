# アーキテクチャ

`meeting process` が PC の中で音声と画像を文字にし、`meeting names` で名前をそろえ、`meeting minutes` が Claude への依頼のファイルを 1 段階ずつ書く。Claude（スキル）は依頼を読んで答えのファイルを書くだけで、音声と画像には触れない。

![ききくらべの構成図。入力の録画・Gemini メモ・チャットを PC の meeting process が文字にして会議フォルダへ書き、PC の Claude Code がスキルの手順で依頼に答えを書く。PC の外に出るのは Claude への文字だけ](figs/architecture.svg)

## 流れ

1. **処理する**（`meeting process`、CPU だけで 1 時間の会議に 45 分ほど）
   - 録音を Parakeet で文字にし、声の違いで話者を分ける。同じ録音を Qwen3-ASR 1.7B・0.6B でも文字にして残す（突き合わせ用）。
   - 録画なら、画面に出た「話している人」の名前と、資料の文字を OCR で読む。
   - 話者に名前を付ける。信頼する順は、Gemini メモの話者 → 画面の「話している人」→ 保存済みの声。発言ごとに照らし合わせ、誰の発言か分かったものは、声で分けた話者に関わらずその人の発言にする。
   - 名前の付かなかった話者を、候補と発言の例つきで一覧する。
2. **名前をそろえる**（`meeting names --set`）: スキルの Claude が、呼びかけや名乗りから名前を付ける。付けた人の声は保存され、次の会議から自動で当たる。
3. **直して書く**（`meeting minutes` を答えのたびに実行）
   1. 突き合わせ: 会議を 5 分ずつに区切り、3 つのモデルの文字を見比べて、発言ごとの文字を書いてもらう。
   2. 修正: 10 分ずつに区切り、資料・チャット・Gemini の文字起こし・辞書を手がかりに、誤りを直す案を出してもらう。指した発言にそのまま含まれる文字だけを直す。
   3. 議事録: 直した発言録の全部から、決まった見出しで書いてもらう。会議名・日時・参加者は `meeting` が付ける。
   - 依頼が多い段階は、3 件ずつまとめてサブエージェントに任せる。議事録を書き終えたら `work\` を消す。
4. **辞書に足す**: 新しく分かった人名・用語のうち書き方に確かな根拠があるものを、Claude が辞書（`%USERPROFILE%\.kikikurabe\words.md`）に足し、足した語をユーザーに伝える。辞書は次の会議の修正と議事録の手がかりになる。

## フォルダ構成

リポジトリの clone が、そのままスキルのフォルダになる。

```text
%USERPROFILE%\.claude\skills\kikikurabe\
├── SKILL.md          スキルの本体。Claude が動かす手順
├── README.md         入口と強み
├── CLAUDE.md         開発の決まり
├── pyproject.toml    meeting コマンドの依存と入口
├── meeting\          meeting コマンドの中身（Python。部品は下の表）
├── tests\            pytest
├── docs\             人が読む説明（このページなど）
│   ├── figs\         図
│   └── adr\          決定の記録（Git に入れず、PC にだけ置く）
├── .claude\          クラウドのセッションの準備（フック）
└── .venv\            meeting を入れた Python（Git に入れない）
```

## 部品と責務

| 部品 | 責務 |
|---|---|
| `cli.py` | `meeting` コマンドの入口（process・names・minutes・voices・config・bench） |
| `meeting.py`・`media.py`・`audio.py` | 入力ファイルの見分け、会議フォルダと日時、録音の長さと開始時刻（ffprobe）、音声の読み込み |
| `models.py`・`asr.py`・`diarize.py` | モデルの取得と置き場、文字起こし、声による話者分け |
| `hotwords.py` | 文字起こしのモデルに渡す人名・用語を集める（`--hotwords`。測った結果、誤りが増えるので既定では使わない） |
| `transcript.py` | 文字起こしと話者分けから発言録を作る |
| `materials.py`・`ocr.py` | 録画の画面の資料（OCR）とチャット。OCR は Windows 標準（Windows 以外は Tesseract） |
| `screen.py` | 録画の画面から「話している人」を読む（Meet の録画と、Meet・Discord の画面録画） |
| `gemini.py` | Gemini メモの文字起こしを読み、時刻を録音に合わせる |
| `naming.py`・`voices.py`・`speaker_names.py`・`review.py` | 名前付け、声の特徴の保存、名前の無い話者の一覧と `--set`、声を聞く確認画面（PC の中だけで開く） |
| `handoff.py`・`crosscheck.py`・`minutes.py` | Claude への依頼のファイルを書き、答えを取り込む。突き合わせ・修正・議事録の頼み方 |
| `dictionary.py`・`text.py` | 辞書を読む、文字のそろえ方 |
| `config.py`・`bench.py` | 設定ファイル、モデルの比較（`meeting bench`） |

## ファイルの置き場

| 置き場 | 中身 |
|---|---|
| スキルのフォルダ `%USERPROFILE%\.claude\skills\kikikurabe`（このリポジトリの clone） | 上の「フォルダ構成」 |
| `%USERPROFILE%\.kikikurabe\` | `config.toml`（設定）、`words.md`（辞書。会議に出た人の名前が入るので Git に入れない）、`models\`（初回に取得、全部で約 13 GB）、`voices\profiles.json`（声の特徴）、`bench\` |
| `ドキュメント\kikikurabe\<YYYY-MM-DD_HHMM_会議名>\` | 会議ごとのフォルダ（下の表） |

| 会議フォルダのファイル | 中身 |
|---|---|
| `minutes.md` | 議事録（概要、議題ごとの議論、決定事項、ToDo、保留事項、要確認事項。根拠の時刻つき） |
| `transcript.md` | 実名つきの発言録（直した文字） |
| `materials.md` | 画面の資料の文字とチャット（どちらかがあるときだけ） |
| `corrections.md` | 直した文字の一覧と根拠 |
| `transcript.json`・`meeting.json`・`materials.json`・`gemini.json`・`speaking.json` | 機械用。直す前の文字は `transcript.json` の `original_text` |
| `work\` | Claude への依頼（`*_request.md`）と答え（`*_answer.*`）。議事録ができたら消える |

- PC のデータを AppData に置かないのは、Claude のデスクトップアプリから動かすと AppData への書き込みがアプリ専用の場所に振り替えられ、ふつうのターミナルからは見えなくなるため。ホームの下は振り替えられない。

## PC の外に出るもの

- 音声と画像は出ない。文字起こし・話者分け・OCR は、すべて PC の中で動く。
- Claude（スキル）が読むのは、`meeting` が書いた依頼のファイルの文字（発言録・資料の文字・チャット・Gemini の文字起こし・辞書）だけ。
- モデルは、初回に GitHub と Hugging Face から取ってくる（版を固定し、重みのハッシュを確かめる）。
