"""Opt-in: run the core on every file below ``CORTEXM_BRINGUP_SAMPLES`` (raw images, mapped at 0x08000000 and 0).

No sample is bundled.  Each file must be analyzed without an unexpected
exception and with every result inside the documented caps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cortexm_bringup.core.bringup import analyze, finish
from cortexm_bringup.core.model import Image, Region
from cortexm_bringup.core.report import markdown, metadata_summary
from cortexm_bringup.core.vectors import MAX_TABLES

SAMPLES = os.environ.get("CORTEXM_BRINGUP_SAMPLES")
pytestmark = pytest.mark.skipif(not SAMPLES, reason="set CORTEXM_BRINGUP_SAMPLES to a directory of firmware images")
MAX_SAMPLE = 64 << 20


def _samples():
    if not SAMPLES:
        return []
    return sorted(p for p in Path(SAMPLES).rglob("*") if p.is_file() and 0 < p.stat().st_size <= MAX_SAMPLE)


@pytest.mark.parametrize("path", _samples(), ids=lambda p: p.name)
@pytest.mark.parametrize("base", [0x08000000, 0x0])
def test_sample(path, base):
    data = path.read_bytes()
    image = Image([Region(base, data)])
    plan = analyze(image)
    assert len(plan.tables) <= MAX_TABLES + 1 and all(f.address % 2 == 0 for f in plan.functions)
    decoded = finish(plan, image)
    assert isinstance(markdown(plan, decoded, path.name), str)
    json.dumps(metadata_summary(plan, decoded))
