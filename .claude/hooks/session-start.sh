#!/bin/bash
# クラウドの Claude Code セッションが始まるたびに、依存パッケージを入れておく。
# 手元（ローカル）のセッションでは何もしない。
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"

# Node.js: package.json があれば入れる
if [ -f package.json ]; then
  npm install --no-audit --no-fund
fi

# Python: pyproject.toml があれば、開発用の道具（pytest、ruff）と文字起こしのライブラリごと入れる
if [ -f pyproject.toml ]; then
  python3 -m pip install --quiet --root-user-action=ignore -e ".[dev,asr,ocr]"
fi
