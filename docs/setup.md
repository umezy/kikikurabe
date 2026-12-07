# 準備とコマンド

## 入れる

ふつうは [README](../README.md) の「はじめる」の文を Claude Code に貼れば、Claude が以下を代わりにやる。手で入れるときは、PowerShell で順に実行する。

Git・Python・ffmpeg を入れ、PowerShell を開き直す。リポジトリは非公開なので、clone のときに GitHub へのログインを求められる。

```powershell
winget install -e --id Git.Git
winget install -e --id Python.Python.3.12
winget install -e --id Gyan.FFmpeg
```

日本語 OCR（画面の資料と「話している人」を読む）は、PowerShell を「管理者として実行」で開いて入れる。`State` が `Installed` なら入っている。

```powershell
Get-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
```

スキルのフォルダに clone し、`meeting` コマンドを入れる。

```powershell
git clone https://github.com/umezy/kikikurabe "$env:USERPROFILE\.claude\skills\kikikurabe"
cd "$env:USERPROFILE\.claude\skills\kikikurabe"
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,asr,ocr]"
.venv\Scripts\meeting config --init
```

- `%USERPROFILE%\.claude\skills\kikikurabe` は、そのまま Claude Code のスキル `kikikurabe` になる（直下に `SKILL.md` があるため）。登録の手順は要らない。どのアカウントの Claude Code でも動く。
- `meeting` は `.venv\Scripts\meeting.exe`。スキルは、自分のフォルダからこのパスで呼ぶ。
- ffmpeg が無くても動くが、録音の長さと開始時刻を、ファイルの更新時刻から推し量ることになる。
- モデルは、初めて使うときに `%USERPROFILE%\.kikikurabe\models` に取ってくる。
- 新しい版にするときは、スキルのフォルダで `git pull` し、`pip install -e` をもう一度実行する。

## コマンド

ふだんはスキルが呼ぶ。詳しくは `meeting <コマンド> --help`。

| コマンド | すること |
|---|---|
| `meeting process recording.mp4 gemini.txt --title "会議名"` | 文字起こし・話者分け・資料と画面の読み取り・確かな名前付け。`--quick`（突き合わせを 0.6B だけに）、`--cross-check a,b`、`--hotwords`（参加者名をモデルに渡す。誤りが増えたので使わない）、`--mic 自分.m4a`、`--speakers 5`、`--no-names`、`--no-screen`、`--output` |
| `meeting names 会議フォルダ --set "話者C=山田"` | 名前を付ける。左に今の名前で付け直し、右を空で外す。`--set "00:12:34=山田"` でその発言 1 つだけ。`--list` で一覧、`--review` で声を聞く画面、`--gemini` で Gemini メモを後から足す |
| `meeting minutes 会議フォルダ` | 依頼を 1 段階ずつ進める（突き合わせ → 修正 → 議事録）。`--restart`、`--force`、`--gemini` |
| `meeting voices` | 保存した声の特徴の一覧（`--delete 名前`） |
| `meeting config` | 設定と辞書の場所。`--init` で設定ファイルと辞書（`%USERPROFILE%\.kikikurabe\words.md`）を作る |
| `meeting bench recording.m4a --start 10:00 --duration 10:00` | 文字起こしと話者分けの候補を比べる（`--asr`、`--diarization`、`--reference`、`--gemini`、`--hotwords`）。結果は [文字起こしの比較](asr-comparison.md) |

## 設定ファイル

`%USERPROFILE%\.kikikurabe\config.toml`。無ければ既定値で動く。

| 項目 | 既定 | 中身 |
|---|---|---|
| `output_dir` | `ドキュメント\kikikurabe` | 会議フォルダの保存先 |
| `keep_audio_days` | 30 | 文字起こしが済んだ音声を残す日数 |
| `[models] transcription` | `parakeet-ja` | 文字起こしのモデル |
| `[models] cross_check` | `["qwen3-asr-1.7b", "qwen3-asr"]` | 突き合わせに使うモデル。`[]` で突き合わせない（十数分で終わり、誤りは少し増える） |
| `[models] diarization` | `sherpa-wespeaker` | 話者分けのモデル |

モデルの名前は `meeting bench` の候補と同じ。

## 画面を録るとき

Discord・Meet を画面録画するときは、参加者の枠が見える表示のまま、PC の音も入れて録る。「話している人」の名前を画面から読むため。

## 開発

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
.venv\Scripts\ruff format --check .
```

本物の設定・モデル・声の置き場を使わずに試すときは、`KIKIKURABE_CONFIG`（設定ファイル）、`KIKIKURABE_MODELS`（モデルの置き場。声は隣の `voices`）、`KIKIKURABE_DICTIONARY`（辞書）で置き場を差し替える。
