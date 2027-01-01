import numpy as np
import pandas as pd

from citybehavex.tessellation.taxonomy import resolve_categories

KNOWN = {"lawyer", "park", "french_restaurant", "bakery", "hotel"}


def _raw(rows):
    return pd.DataFrame(rows, columns=["primary", "hierarchy", "basic", "alternates"])


def test_prefers_primary_then_alias_then_hierarchy_then_basic_then_alternate():
    raw = _raw(
        [
            ("park", None, None, None),
            ("attorney_or_law_firm", None, None, None),
            ("breton_creperie", ["food", "french_restaurant", "breton_creperie"], None, None),
            ("x", None, "bakery", None),
            ("y", None, None, np.array(["hotel"])),
        ]
    )
    assert resolve_categories(raw, KNOWN).tolist() == [
        "park",
        "lawyer",
        "french_restaurant",
        "bakery",
        "hotel",
    ]


def test_keeps_primary_when_nothing_matches_and_tolerates_missing_values():
    raw = _raw([("mystery", pd.NA, pd.NA, pd.NA), (None, None, None, None)])
    out = resolve_categories(raw, KNOWN)
    assert out.iloc[0] == "mystery"
    assert pd.isna(out.iloc[1])
