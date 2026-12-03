# Apply the shared matplotlib style used by all report figures.
from __future__ import annotations

import matplotlib.pyplot as plt

from report_assets.config import STYLE_PARAMS


# Apply the report-wide typography and plot styling.
def apply_style() -> None:
    plt.rcParams.update(STYLE_PARAMS)

