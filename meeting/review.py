"""話者に名前を付ける確認画面。PC の中だけで開くページ（127.0.0.1）として出す。

音声の抜粋はファイルに書かず、ページから求められたときに録音から切り出して返す。
"""

from __future__ import annotations

import html
import io
import json
import secrets
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

from meeting.audio import SAMPLE_RATE
from meeting.naming import Suggestion
from meeting.transcript import clock

# 話者ごとに見せる発言の数と、抜粋の最長
SAMPLES_PER_SPEAKER = 3
MAX_CLIP_SEC = 15.0


def examples(utterances, speaker: str) -> list:
    """その人の発言のうち、長いものから SAMPLES_PER_SPEAKER 個を、時刻の順に。"""
    mine = [u for u in utterances if u.speaker == speaker]
    longest = sorted(mine, key=lambda u: len(u.text), reverse=True)[:SAMPLES_PER_SPEAKER]
    return sorted(longest, key=lambda u: u.start)


def wav_bytes(samples: np.ndarray) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def page(title: str, suggestions: dict[str, Suggestion], utterances, token: str) -> str:
    e = html.escape
    all_names = sorted({c for s in suggestions.values() for c in s.candidates})
    rows = []
    for i, (speaker, s) in enumerate(suggestions.items()):
        items = []
        for k, u in enumerate(examples(utterances, speaker)):
            items.append(
                f'<li><button type="button" data-src="/{token}/clip/{i}/{k}">▶</button> '
                f"<span class=t>{clock(u.start)}</span> {e(u.text)}</li>"
            )
        note = f"<p class=note>{e(s.source)}: {e(s.detail)}</p>" if s.source else ""
        badge = "<span class=ok>確認なしで付けます</span>" if s.confident else ""
        rows.append(
            f"<section><h2>{e(speaker)} {badge}</h2><ul>{''.join(items)}</ul>{note}"
            f'<label>名前 <input name="{e(speaker)}" value="{e(s.name)}" list=names '
            f'placeholder="分からなければ空のまま"></label></section>'
        )
    options = "".join(f'<option value="{e(n)}">' for n in all_names)
    return f"""<!doctype html>
<html lang=ja><head><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>話者の名前: {e(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;line-height:1.6}}
section{{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:12px 0}}
h2{{font-size:1.1em;margin:0 0 4px}} ul{{padding-left:1.2em;margin:4px 0}}
.t{{color:#666;font-variant-numeric:tabular-nums}} .note{{color:#555;font-size:.9em;margin:4px 0}}
.ok{{font-size:.8em;color:#0a6;margin-left:8px}} input{{font-size:1em;padding:4px 8px;width:16em}}
button{{cursor:pointer}} #save{{font-size:1.1em;padding:8px 24px;margin:16px 0}}
@media (prefers-color-scheme:dark){{body{{background:#1e1e1e;color:#ddd}}section{{border-color:#555}}
.t,.note{{color:#aaa}}}}
</style></head><body>
<h1>話者の名前: {e(title)}</h1>
<p>▶ で声を聞き、名前を入れて「保存」を押してください。同じ人が 2 つに分かれていたら、同じ名前を入れるとまとまります。</p>
<form id=f>{"".join(rows)}<datalist id=names>{options}</datalist>
<button id=save type=submit>保存</button></form>
<p id=done hidden>保存しました。このページは閉じてかまいません。</p>
<audio id=player></audio>
<script>
const player=document.getElementById('player');
document.querySelectorAll('button[data-src]').forEach(b=>b.onclick=()=>{{player.src=b.dataset.src;player.play();}});
document.getElementById('f').onsubmit=async ev=>{{
  ev.preventDefault();
  const names={{}};
  document.querySelectorAll('input[name]').forEach(i=>names[i.name]=i.value);
  const r=await fetch('/{token}/save',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(names)}});
  if(r.ok){{document.getElementById('f').hidden=true;document.getElementById('done').hidden=false;}}
}};
</script></body></html>
"""


class Review:
    """確認画面を出して、名前が保存されるまで待つ。"""

    def __init__(self, title, suggestions, utterances, samples: np.ndarray | None, offset: float):
        self.title = title
        self.suggestions = suggestions
        self.utterances = utterances
        self.samples = samples
        self.offset = offset
        self.token = secrets.token_urlsafe(16)
        self.result: dict[str, str] | None = None
        self._done = threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/{self.token}/"

    def clip(self, speaker_index: int, k: int) -> bytes | None:
        if self.samples is None:
            return None
        speakers = list(self.suggestions)
        if not 0 <= speaker_index < len(speakers):
            return None
        chosen = examples(self.utterances, speakers[speaker_index])
        if not 0 <= k < len(chosen):
            return None
        u = chosen[k]
        a = max(0, int((u.start - self.offset) * SAMPLE_RATE))
        b = min(
            self.samples.size, int((min(u.end, u.start + MAX_CLIP_SEC) - self.offset) * SAMPLE_RATE)
        )
        return wav_bytes(self.samples[a:b]) if b > a else None

    def _handler(self):
        review = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body: bytes = b"", content_type="text/plain; charset=utf-8"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parts = urlparse(self.path).path.strip("/").split("/")
                if parts[:1] != [review.token]:
                    return self._send(404)
                if parts[1:] == [] or parts[1:] == [""]:
                    body = page(review.title, review.suggestions, review.utterances, review.token)
                    return self._send(200, body.encode("utf-8"), "text/html; charset=utf-8")
                if len(parts) == 4 and parts[1] == "clip":
                    try:
                        data = review.clip(int(parts[2]), int(parts[3]))
                    except ValueError:
                        data = None
                    if data is not None:
                        return self._send(200, data, "audio/wav")
                return self._send(404)

            def do_POST(self):
                if urlparse(self.path).path.strip("/") != f"{review.token}/save":
                    return self._send(404)
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    names = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return self._send(400)
                if not isinstance(names, dict):
                    return self._send(400)
                review.result = {
                    k: str(v)
                    for k, v in names.items()
                    if k in review.suggestions and isinstance(v, str)
                }
                self._send(200, b"ok")
                review._done.set()

        return Handler

    def run(self, open_browser: bool = True, log=print) -> dict[str, str]:
        thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        thread.start()
        log(f"確認画面を開きます: {self.url}")
        if open_browser:
            webbrowser.open(self.url)
        try:
            self._done.wait()
        finally:
            self._server.shutdown()
            self._server.server_close()
        return self.result or {}

    def close(self) -> None:
        self._server.server_close()
