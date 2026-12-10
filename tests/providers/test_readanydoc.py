import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wholedoc_bench.providers import RawResult
from wholedoc_bench.providers import readanydoc as provider_module
from wholedoc_bench.providers.readanydoc import ReadAnyDocProvider
from wholedoc_bench.schema import ElementClass


def _raw() -> RawResult:
    block = {
        "type": "Title",
        "content": "# Annual report",
        "bbox": {"left": 0.1, "top": 0.05, "width": 0.5, "height": 0.04, "page": 1},
    }
    response = {"result": {"chunks": [{"content": "# Annual report", "blocks": [block]}]}}
    usage = {"input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.00027}
    return RawResult(
        provider="readanydoc",
        document_id="d",
        payload={"response": response, "pages": 1, "usage": usage},
    )


def test_readanydoc_normalizes_its_reducto_shaped_response() -> None:
    prediction = ReadAnyDocProvider().normalize(_raw())
    assert prediction.markdown == "# Annual report"
    (item,) = prediction.layout
    assert item.cls == ElementClass.HEADING
    assert item.page == 0
    assert item.box == pytest.approx((0.1, 0.05, 0.5, 0.04))


def test_readanydoc_usage_counts_tokens() -> None:
    assert ReadAnyDocProvider().usage(_raw()) == {
        "input_tokens": 1200.0,
        "output_tokens": 300.0,
        "handwriting_input_tokens": 0.0,
        "handwriting_output_tokens": 0.0,
    }


def test_readanydoc_config_takes_read_figures_only() -> None:
    assert ReadAnyDocProvider({"read_figures": False}).config == {"read_figures": False}
    assert ReadAnyDocProvider().config == {"read_figures": True}
    with pytest.raises(ValueError):
        ReadAnyDocProvider({"mode": "fast"})
    with pytest.raises(ValueError):
        ReadAnyDocProvider({"read_figures": "yes"})


def test_readanydoc_usage_meters_the_sonnet_handwriting_reader_on_its_own() -> None:
    raw = _raw()
    raw.payload["usage"] = {
        "input_tokens": 5000,
        "output_tokens": 900,
        "by_model": {
            "claude-haiku-5-5": {"calls": 3, "input_tokens": 3800, "output_tokens": 700},
            "claude-sonnet-5-5": {"calls": 1, "input_tokens": 1200, "output_tokens": 200},
        },
    }
    assert ReadAnyDocProvider().usage(raw) == {
        "input_tokens": 3800.0,
        "output_tokens": 700.0,
        "handwriting_input_tokens": 1200.0,
        "handwriting_output_tokens": 200.0,
    }


def test_readanydoc_prepare_needs_the_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-do-not-persist-42")
    monkeypatch.setitem(sys.modules, "readanydoc", None)
    with pytest.raises(ValueError, match="uv sync --extra readanydoc"):
        ReadAnyDocProvider().prepare()


def test_readanydoc_fetch_calls_parse_and_saves_the_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, bool]] = []
    response = {"result": {"chunks": []}}

    class FakeUsage:
        def model_dump(self) -> dict[str, Any]:
            return {"input_tokens": 10, "output_tokens": 2, "by_model": {}}

    def parse(path: str, *, read_figures: bool) -> SimpleNamespace:
        calls.append((path, read_figures))
        return SimpleNamespace(raw=response, pages=2, usage=FakeUsage())

    monkeypatch.setitem(sys.modules, "readanydoc", SimpleNamespace(parse=parse))
    monkeypatch.setattr(provider_module.importlib.metadata, "version", lambda name: "0.4.13")
    document = tmp_path / "doc-1" / "document.pdf"
    document.parent.mkdir()
    document.write_bytes(b"%PDF-1.7")

    raw = ReadAnyDocProvider().fetch(document)

    assert calls == [(str(document), True)]
    assert raw.provider == "readanydoc"
    assert raw.document_id == "doc-1"
    assert raw.payload == {
        "response": response,
        "pages": 2,
        "usage": {"input_tokens": 10, "output_tokens": 2, "by_model": {}},
    }
    assert raw.metadata == {"version": "readanydoc 0.4.13"}
