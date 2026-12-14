"""Shared, deterministic brightness lookup for calibration and live vision.

Apply the same lookup to every RGB/BGR channel before converting to HSV.
Pillow's Image.point and OpenCV's LUT consume the same 256 integer values.
"""
import math


def brightness_lut(settings=None):
    """Return a cached-by-the-caller 8-bit lookup; gamma > 1 brightens shadows.

    gamma/gain are unitless, finite numbers in [0.25, 4]. Missing settings use
    identity, so older configurations retain their original color calibration.
    """
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError("IMAGE_PROCESSING_MUST_BE_AN_OBJECT")
    gamma, gain = settings.get("gamma", 1.0), settings.get("gain", 1.0)
    for name, value in (("GAMMA", gamma), ("GAIN", gain)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0.25 <= value <= 4:
            raise ValueError("IMAGE_PROCESSING_%s_OUT_OF_RANGE" % name)
    return [min(255, max(0, round(255 * gain * (value / 255) ** (1 / gamma))))
            for value in range(256)]
