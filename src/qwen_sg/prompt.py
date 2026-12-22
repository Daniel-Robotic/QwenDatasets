from __future__ import annotations

import json

from qwen_sg.catalog import Catalog
from qwen_sg.models import Message, PublicCase
from qwen_sg.sg2_models import Sg2PublicCase


def render(case: PublicCase | Sg2PublicCase, catalog: Catalog) -> list[Message]:
    """Render the model input strictly from public data and the full catalog.

    The task is the only user message; every other public field and all
    catalog sections go to the system message.  Absolute coordinates, private
    expectations and events are never present in ``PublicCase`` or
    ``Sg2PublicCase``.  The sg-1 path keeps byte-for-byte compatible output.
    """
    # Same bytes as json.dumps({"context": ..., "catalog": ...},
    # sort_keys=True) but the large catalog JSON is cached on the catalog.
    context = json.dumps(
        case.public_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    system = (
        '{"catalog":'
        + catalog.public_payload_json()
        + ',"context":'
        + context
        + "}"
    )
    return [
        Message(role="system", content=system),
        Message(role="user", content=case.task),
    ]
