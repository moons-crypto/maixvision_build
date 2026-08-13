"""Detect the vertical separator between source and target regions."""

import cv2
import numpy as np

import config


def detect_divider(warped_bgr):
    h, w = warped_bgr.shape[:2]
    center = w // 2
    half = int(config.DIVIDER_SEARCH_HALF_MM * config.WARP_PX_PER_MM)
    x0, x1 = max(0, center - half), min(w, center + half)

    # Only inspect a sparse central strip.  The old implementation converted,
    # blurred and Sobel-filtered the entire 594x420 paper on every frame.
    # A vertical divider needs horizontal contrast only, so an 8-bit adjacent
    # column difference is sufficient and much cheaper on MaixCAM.
    strip = warped_bgr[
        ::max(1, config.DIVIDER_ROW_STEP), x0:x1
    ]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    local = np.mean(cv2.absdiff(gray[:, 2:], gray[:, :-2]), axis=0)
    if local.size < 3 or float(np.max(local)) < 4.0:
        return center, False, 0.0, None

    # absdiff output position is centred one pixel to its right.
    peak_local = int(np.argmax(local))
    peak = peak_local + x0 + 1
    max_half_width = int(
        config.DIVIDER_MAX_THICKNESS_MM * config.WARP_PX_PER_MM
    ) + 4
    search_lo = max(0, peak_local - max_half_width)
    search_hi = min(len(local), peak_local + max_half_width + 1)
    # The opposite edge of the black line is the strongest peak nearby. Their
    # midpoint is the separator centre.
    nearby = local[search_lo:search_hi].copy()
    exclusion_lo = max(0, peak_local - search_lo - 2)
    exclusion_hi = min(len(nearby), peak_local - search_lo + 3)
    nearby[exclusion_lo:exclusion_hi] = 0
    second_local = int(np.argmax(nearby)) + search_lo
    second = second_local + x0 + 1
    line_x = int(round((peak + second) * 0.5))

    peak_strength = 0.5 * (local[peak_local] + local[second_local])
    baseline = float(np.median(local)) + 1e-6
    strength_ratio = float(peak_strength / baseline)
    confidence = min(1.0, max(0.0, (strength_ratio - 1.5) / 6.0))
    detected = strength_ratio >= 2.2
    return line_x if detected else center, detected, confidence, None
