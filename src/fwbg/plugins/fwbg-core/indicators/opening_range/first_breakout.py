"""Helpers for one-shot opening-range breakout events."""

import numpy as np
import pandas as pd

ORB_BASE_FEATURES = [
    "range",
    "position",
    "breakout_up",
    "breakout_down",
    "breakout_first_up",
    "breakout_first_down",
    "breakout_dist",
    "range_vs_atr",
    "poc_dist",
    "sl_dist",
    "or_high",
    "or_low",
    "or_midpoint",
    "post_bull",
    "post_bear",
]

ORB_SIGNAL_SUFFIXES = (
    "_breakout_up",
    "_breakout_down",
    "_breakout_first_up",
    "_breakout_first_down",
    "_retest_bull",
    "_retest_bear",
)


def first_breakout_events(above: np.ndarray, below: np.ndarray, session_id: np.ndarray):
    """Return direction-specific events for the first valid break per session."""
    any_breakout = above | below
    break_count = (
        pd.Series(any_breakout.astype(np.int8))
        .groupby(np.asarray(session_id))
        .cumsum()
        .to_numpy()
    )
    prior_any_breakout = break_count > any_breakout.astype(np.int8)
    return above & ~prior_any_breakout, below & ~prior_any_breakout


def add_first_breakout_features(
    features, prefix, above, below, session_id, valid, index
):
    first_up, first_down = first_breakout_events(above, below, session_id)
    features[f"{prefix}_breakout_first_up"] = pd.Series(
        first_up.astype(float), index=index
    ).where(valid, np.nan)
    features[f"{prefix}_breakout_first_down"] = pd.Series(
        first_down.astype(float), index=index
    ).where(valid, np.nan)
