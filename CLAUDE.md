# kikikurabe

録画・録音し終えた会議から、実名つきの発言録と議事録を作る Claude のスキル。人向けの説明は [README](README.md) と [docs](docs/README.md)、スキルの手順は [SKILL.md](SKILL.md)。

## 鉄則（破らない）

- 会議の音声と画像は PC の外に出さない。文字起こし・話者分け・OCR は PC の中で動かし、Claude には `meeting` が書いた文字だけを渡す。
- 議事録には、発言録・資料・チャットに無いことを推測で書かない。分からないことは「要確認事項」に書く。
- 本物の会議のデータ（録画・録音・Gemini メモ・発言録・議事録）と、本物の人名・発言をコミットしない。テストと文書の例は作り物の名前にする。
- `meeting` の中から Claude を呼ばない。修正と議事録は、スキルを動かしている Claude が依頼のファイルに答えて書く。

## 開発

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
.venv\Scripts\ruff format --check .
```

- テストは本物の置き場を読み書きしない。試しに動かすときも、`KIKIKURABE_CONFIG`・`KIKIKURABE_MODELS`・`KIKIKURABE_DICTIONARY` で置き場を差し替える。
- ファイル名は英語にする（会議フォルダの中も、リポジトリの中も）。
- 文書の書き方は [docs/README.md](docs/README.md) の「書き方」に従う。

## 決定の残し方

**システムの作りを決めたら、** そのたびに `docs/adr/` に ADR を 1 本足し、`docs/adr/README.md` の一覧にも 1 行足す。
部品の分け方、データの流れ、データの置き場、外とのつなぎ方、上の鉄則を変える決定が、これに当たる。決定と同じ作業の中で書く。

- **`docs/adr/` は Git に入れない（`.gitignore`）。** ADR は PC のスキルのフォルダ（`%USERPROFILE%\.claude\skills\kikikurabe\docs\adr\`）だけに置く。クラウドのセッションには無いので、クラウドで作りを決めたときは、PR の説明に「ADR に書くこと」として残し、PC のセッションが ADR に書き写す。
- それ以外の決定（細かい振る舞い、セットアップの手順、文書の構成）は ADR にしない。理由はコミットメッセージか PR の説明に書き、いまの決まりはこの CLAUDE.md か docs の該当ページに書く。
- 1 決定 1 ファイル、連番（`NNNN-短い英語の題.md`）。形は MADR 4.0 で、雛形は `docs/adr/template.md`。1 画面に収まる長さで書く。
- **過去の ADR は書き換えない。** 決定を変えるときは新しい ADR を足し、同じ作業で古い方に記す。丸ごと変えたら `status: superseded by ADR-NNNN`、一部だけなら `amended-by` と補足。
- まだ決まっていないことは [docs/open-questions.md](docs/open-questions.md)。決まったら上の分け方で書き、未決事項から外す。
