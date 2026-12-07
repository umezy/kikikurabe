import hashlib
import sys
import types

import pytest

from meeting import models


@pytest.fixture
def fake_hub(monkeypatch):
    """Hugging Face から取る代わりに、決めておいた中身を書く。"""
    contents = {"model.onnx": b"weights", "tokenizer/vocab.json": b"{}"}
    files = {path: hashlib.sha256(data).hexdigest() for path, data in contents.items()}
    # 小さな設定のファイルは確かめない
    files["tokenizer/vocab.json"] = None
    monkeypatch.setitem(models.HF_MODELS, "fake", ("someone/fake", "abc123", files))
    calls = []

    def hf_hub_download(repo, path, *, revision, local_dir, force_download):
        calls.append((repo, path, revision, force_download))
        dest = local_dir / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(contents[path])

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download)
    )
    return contents, calls


def test_決まった版を取ってきて中身を確かめる(fake_hub):
    _, calls = fake_hub

    folder = models.ensure_hf("fake")

    assert folder == models.models_dir() / "huggingface" / "someone--fake"
    assert (folder / "tokenizer" / "vocab.json").read_bytes() == b"{}"
    assert calls == [
        ("someone/fake", "model.onnx", "abc123", False),
        ("someone/fake", "tokenizer/vocab.json", "abc123", False),
    ]
    # 確かめ終えたら、次からは取りにも確かめにも行かない
    (folder / "model.onnx").write_bytes(b"changed")
    assert models.ensure_hf("fake") == folder
    assert len(calls) == 2


def test_壊れていたら消して知らせ_次は取り直す(fake_hub):
    contents, calls = fake_hub
    contents["model.onnx"] = b"broken"

    with pytest.raises(OSError, match="壊れていました: fake の model.onnx"):
        models.ensure_hf("fake")
    folder = models.models_dir() / "huggingface" / "someone--fake"
    assert not (folder / "model.onnx").exists()

    contents["model.onnx"] = b"weights"
    models.ensure_hf("fake")
    assert [c[1] for c in calls] == ["model.onnx", "model.onnx", "tokenizer/vocab.json"]
