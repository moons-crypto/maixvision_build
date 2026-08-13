"""Local ROI edge re-detection after a piece is placed."""

import cv2
import numpy as np

import config


def verify_placement(warped_bgr, placement, tolerance_mm=2.0):
    polygon_px = np.rint(
        placement.polygon_mm * config.WARP_PX_PER_MM
    ).astype(np.int32)
    margin = int(round(tolerance_mm * config.WARP_PX_PER_MM)) + 4
    x, y, w, h = cv2.boundingRect(polygon_px)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1 = min(warped_bgr.shape[1], x + w + margin)
    y1 = min(warped_bgr.shape[0], y + h + margin)
    if x1 <= x0 or y1 <= y0:
        return {"ok": False, "edge_coverage": 0.0}

    roi = warped_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    actual_edges = cv2.Canny(gray, config.PIECE_CANNY_LOW,
                             config.PIECE_CANNY_HIGH)
    expected = np.zeros(gray.shape, np.uint8)
    local_polygon = polygon_px - np.array([x0, y0], np.int32)
    cv2.polylines(expected, [local_polygon], True, 255, 1)
    radius = max(1, int(round(tolerance_mm * config.WARP_PX_PER_MM)))
    expected_band = cv2.dilate(
        expected, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
        )
    )
    expected_pixels = max(1, cv2.countNonZero(expected))
    matched = cv2.bitwise_and(
        cv2.dilate(actual_edges, np.ones((3, 3), np.uint8)), expected_band
    )
    coverage = min(1.0, cv2.countNonZero(matched) / float(expected_pixels))
    return {"ok": coverage >= 0.70, "edge_coverage": float(coverage)}
