"""Apply the shared matplotlib style used by all report figures."""
from __future__ import annotations

import matplotlib.pyplot as plt

from report_assets.config import STYLE_PARAMS


def apply_style() -> None:
    """Apply the report-wide typography and plot styling."""
    plt.rcParams.update(STYLE_PARAMS)

