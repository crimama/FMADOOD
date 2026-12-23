"""Common print settings for the experimental panels in the Korean manuscript."""
import shutil
import subprocess

import matplotlib
from matplotlib import font_manager

INK = "#172B3E"
GRAY = "#41566A"
TEAL = "#006F67"
BLUE = "#185B9D"
ORANGE = "#B84917"


def configure():
    font = "Times New Roman"
    if shutil.which("fc-list"):
        paths = subprocess.check_output(["fc-list", "-f", "%{file}\n", font], text=True)
        for path in paths.splitlines():
            font_manager.fontManager.addfont(path)
    font_manager.findfont(font, fallback_to_default=False)
    matplotlib.rcParams.update({
        "font.family": font, "font.size": 8, "pdf.fonttype": 42,
        "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
        "image.composite_image": False,
    })
