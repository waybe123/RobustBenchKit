"""Render raw confidence against observed accuracy."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).parent
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], "k--", label="Ideal")
for r in json.loads((root / "results.json").read_text())["results"][:4]:
    mass, x, y = zip(*r["diagram"])
    ax.plot(x, y, "o-", label=r["name"])
ax.set(
    xlabel="Mean confidence",
    ylabel="Observed accuracy",
    title="Digits • reliability before calibration",
)
ax.legend()
fig.tight_layout()
fig.savefig(root / "reliability.png")
