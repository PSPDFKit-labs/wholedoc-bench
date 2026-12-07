"""ReadAnyDoc (github.com/arpitpatel25/ReadAnyDoc), an Apache-2.0 parser that runs on the user's
own Anthropic key. Its parse response has the same shape as Reducto's (chunks of typed blocks with
page boxes as fractions of the page), so the Reducto normalizer turns it into a Prediction."""

import importlib.metadata
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from wholedoc_bench.providers.base import Provider, RawResult
from wholedoc_bench.providers.credentials import require_env
from wholedoc_bench.providers.reducto import ReductoProvider
from wholedoc_bench.schema import Prediction

USAGE_METERS = ("input_tokens", "output_tokens")


class ReadAnyDocProvider(Provider):
    name: ClassVar[str] = "readanydoc"
    meters: ClassVar[frozenset[str]] = frozenset(USAGE_METERS)

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ValueError("provider config must be a JSON object")
        if unknown := config.keys() - {"read_figures"}:
            raise ValueError(f"{cls.name}: unsupported config keys: {', '.join(sorted(unknown))}")
        figures = config.get("read_figures", False)
        if not isinstance(figures, bool):
            raise ValueError(f"{cls.name}: read_figures must be true or false")
        return {"read_figures": figures}

    def prepare(self) -> None:
        require_env("ANTHROPIC_API_KEY")

    def fetch(self, document_path: Path) -> RawResult:
        import readanydoc  # pyright: ignore[reportMissingImports]

        result = readanydoc.parse(str(document_path), read_figures=self.config["read_figures"])
        return RawResult(
            provider=self.name,
            document_id=document_path.parent.name,
            payload={
                "response": result.raw,
                "pages": result.pages,
                "usage": result.usage.model_dump(),
            },
            metadata={"version": f"readanydoc {importlib.metadata.version('readanydoc')}"},
        )

    def normalize(self, raw: RawResult) -> Prediction:
        return ReductoProvider.normalize(self, replace(raw, payload=raw.payload["response"]))  # type: ignore[arg-type]

    def usage(self, raw: RawResult) -> dict[str, float]:
        usage: dict[str, Any] = raw.payload["usage"]
        return {meter: float(usage.get(meter) or 0) for meter in USAGE_METERS}
