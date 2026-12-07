import pytest

from wholedoc_bench.providers import RawResult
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
    assert ReadAnyDocProvider().usage(_raw()) == {"input_tokens": 1200.0, "output_tokens": 300.0}


def test_readanydoc_config_takes_read_figures_only() -> None:
    assert ReadAnyDocProvider({"read_figures": True}).config == {"read_figures": True}
    assert ReadAnyDocProvider().config == {"read_figures": False}
    with pytest.raises(ValueError):
        ReadAnyDocProvider({"mode": "fast"})
    with pytest.raises(ValueError):
        ReadAnyDocProvider({"read_figures": "yes"})
