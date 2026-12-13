"""Load only RGB goal images recorded before the trial."""

import numpy as np
from PIL import Image


def load_goal(directory, name):
    with Image.open(directory / f"{name}.png") as image:
        return np.array(image.convert("RGB"))
