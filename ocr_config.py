"""Settings for ocr_pdf.py: YAML files in, option names checked against PaddleOCR itself."""
import inspect
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from paddleocr import PaddleOCRVL

DEFAULT = Path(__file__).parent / "settings" / "default.yaml"

# Each settings section is passed as keyword arguments to one PaddleOCR call.
TARGETS = {
    "pipeline": PaddleOCRVL.__init__,
    "predict": PaddleOCRVL.predict,
    "restructure_pages": PaddleOCRVL.restructure_pages,
}
# Parameters that are not options. For `pipeline`, ocr_pdf.py sets three itself.
NOT_OPTIONS = {"self", "input", "res_list", "kwargs"}
FIXED_IN_CODE = {"pipeline_version", "vl_rec_backend", "vl_rec_server_url"}


@dataclass(frozen=True)
class Settings:
    pipeline: dict = field(default_factory=dict)  # PaddleOCRVL(...)
    predict: dict = field(default_factory=dict)  # pipeline.predict(pdf, ...)
    restructure_pages: dict = field(default_factory=dict)  # pipeline.restructure_pages(pages, ...)

    @classmethod
    def load(cls, override: Path | None = None) -> "Settings":
        """settings/default.yaml, with `override` laid on top (key by key)."""
        merged: dict = {}
        for path in (DEFAULT, override):
            if path:
                for section, options in yaml.safe_load(path.read_text()).items():
                    merged.setdefault(section, {}).update(options or {})
        settings = cls(**merged)  # an unknown section name raises TypeError here
        settings.validate()
        return settings

    def validate(self) -> None:
        """Stop on option names that the PaddleOCR call does not have (typos)."""
        for section, func in TARGETS.items():
            valid = set(inspect.signature(func).parameters) - NOT_OPTIONS
            if section == "pipeline":
                valid -= FIXED_IN_CODE
            unknown = set(getattr(self, section)) - valid
            if unknown:
                raise ValueError(
                    f"settings '{section}': unknown option(s) {sorted(unknown)}. "
                    f"Valid: {sorted(valid)}"
                )
