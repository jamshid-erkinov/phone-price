import numpy as np

FEATURES = ["ram", "storage", "chip", "battery", "screen", "brand"]
CLASSES = ["budget", "middle", "upper", "flagship"]


def matrix(ram, storage, chip, battery, screen, brand):
    """RAM and storage double from step to step, so logs make each step the same size. chip: nanometres."""
    return np.column_stack([np.log2(ram), np.log2(storage), np.log2(chip), np.asarray(battery, float) / 1000, screen, brand])
