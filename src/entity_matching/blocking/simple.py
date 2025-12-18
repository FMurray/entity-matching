from __future__ import annotations

import pandas as pd


def all_pairs(left: pd.DataFrame, right: pd.DataFrame, *, left_id_col: str, right_id_col: str) -> pd.DataFrame:
    """
    Cartesian product candidate generation.
    Use only for tiny datasets / smoke tests.
    """

    l = left[[left_id_col]].copy()
    r = right[[right_id_col]].copy()
    l["_tmp"] = 1
    r["_tmp"] = 1
    out = l.merge(r, on="_tmp").drop(columns=["_tmp"])
    return out


def block_on_key(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_id_col: str,
    right_id_col: str,
    left_block_col: str,
    right_block_col: str | None = None,
) -> pd.DataFrame:
    """
    Block by exact key equality, then emit candidate pairs.
    """

    if right_block_col is None:
        right_block_col = left_block_col

    l = left[[left_id_col, left_block_col]].copy()
    r = right[[right_id_col, right_block_col]].copy()
    l = l.rename(columns={left_block_col: "_block"})
    r = r.rename(columns={right_block_col: "_block"})
    out = l.merge(r, on="_block", how="inner").drop(columns=["_block"])
    return out


