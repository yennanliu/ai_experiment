"""Report-document format upgrades (tech design §6).

When the query-spec JSON shape changes, bump CURRENT_SPEC_FORMAT and add
UPGRADES[n] = a function turning a format-n document into format n+1.
Documents are upgraded on read; the store saves the upgraded form as its own
version (source='upgrade') the next time the report is saved.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

CURRENT_SPEC_FORMAT = 1
UPGRADES: dict[int, Callable[[dict], dict]] = {}


class SpecFormatError(Exception):
    pass


def upgrade(doc: dict) -> tuple[dict, bool]:
    """Return (document in the current format, whether it changed). The input is not modified."""
    fmt = doc.get("spec_format", 1)
    if fmt > CURRENT_SPEC_FORMAT:
        raise SpecFormatError(f"spec_format {fmt} is newer than this app understands ({CURRENT_SPEC_FORMAT})")
    if fmt == CURRENT_SPEC_FORMAT:
        return doc, False
    out = copy.deepcopy(doc)
    while fmt < CURRENT_SPEC_FORMAT:
        out = UPGRADES[fmt](out)
        fmt += 1
        out["spec_format"] = fmt
    return out, True
