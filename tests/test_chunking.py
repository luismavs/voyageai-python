"""Tests for voyageai.chunking helpers."""
from __future__ import annotations

import builtins
import sys

import pytest

import voyageai.chunking as chunking


def test_default_chunk_fn_raises_friendly_error_without_extra(monkeypatch):
    """When langchain_text_splitters is not importable, raise a clear ImportError."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("langchain_text_splitters"):
            raise ImportError("simulated missing extra")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "langchain_text_splitters", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="voyageai\\[chunking\\]"):
        chunking.default_chunk_fn()


def test_default_chunk_fn_works_when_extra_present():
    """Sanity: when the dep is installed, the helper splits text."""
    pytest.importorskip("langchain_text_splitters")
    split = chunking.default_chunk_fn(chunk_size=16)
    out = split("hello world. " * 10)
    assert isinstance(out, list)
    assert all(isinstance(s, str) for s in out)
    assert len(out) >= 2
