"""Global settings shared by data loading, model, losses and decoding."""

# Network input size (H, W). Images are zero-padded to a square and resized.
IMG_SIZE = (448, 448)

# Maximum number of annotated boxes kept per image and per pyramid level.
MAX_BOXES = 10

# Pyramid levels used for prediction.
LEVELS = ("P3", "P4", "P5")
