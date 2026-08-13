"""Segment and describe puzzle pieces in the upper half of the A4 sheet."""

import math
import itertools
import cv2
import numpy as np

import config
from geometry import ensure_ccw, polygon_centroid
from models import Piece
from shape_features import (
    hu_descriptor,
    normalized_edge_ratios,
)


class PieceTemporalFilter:
    """Stable IDs plus short-term persistence for intermittent detections."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 0

    def reset(self):
        self.tracks = {}
        self.next_id = 0

    def update(self, detections):
        pairs = []
        for track_id, track in self.tracks.items():
            old_center = track["piece"].source_center_mm
            for detection_index, detection in enumerate(detections):
                distance = float(np.linalg.norm(
                    old_center - detection.source_center_mm
                ))
                if distance <= config.PIECE_TRACK_MATCH_MM:
                    pairs.append((distance, track_id, detection_index))
        pairs.sort(key=lambda item: item[0])
        used_tracks = set()
        used_detections = set()
        for _, track_id, detection_index in pairs:
            if track_id in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(detection_index)
            detection = detections[detection_index]
            track = self.tracks[track_id]
            detection.piece_id = track_id
            track["history"].append(detection)
            track["history"] = track["history"][-config.PIECE_TRACK_HISTORY:]
            track["piece"] = self._smoothed_piece(track["history"], detection)
            track["hits"] += 1
            track["misses"] = 0
            track["confirmed"] = (
                track["confirmed"] or
                track["hits"] >= config.PIECE_TRACK_CONFIRM_FRAMES
            )

        for track_id in list(self.tracks):
            if track_id not in used_tracks:
                self.tracks[track_id]["misses"] += 1
                if self.tracks[track_id]["misses"] > \
                        config.PIECE_TRACK_KEEP_MISSES:
                    del self.tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue
            track_id = self.next_id
            self.next_id += 1
            detection.piece_id = track_id
            self.tracks[track_id] = {
                "piece": detection,
                "history": [detection],
                "hits": 1,
                "misses": 0,
                "confirmed": config.PIECE_TRACK_CONFIRM_FRAMES <= 1,
            }

        output = [
            track["piece"] for track in self.tracks.values()
            if track["confirmed"] and track["misses"] <=
            config.PIECE_TRACK_KEEP_MISSES
        ]
        output.sort(key=lambda piece: piece.piece_id)
        return output

    @staticmethod
    def _smoothed_piece(history, latest):
        latest.source_center_mm = np.median(np.stack([
            piece.source_center_mm for piece in history
        ]), axis=0).astype(np.float32)
        latest.grasp_mm = np.median(np.stack([
            piece.grasp_mm for piece in history
        ]), axis=0).astype(np.float32)
        return latest


def _safe_grasp(contour, shape, centroid_px=None):
    # Distance transform only the piece bounding box. Creating and processing
    # a full 594x420 mask once per piece caused a large avoidable delay.
    x, y, w, h = cv2.boundingRect(contour)
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    local_contour = contour.copy()
    local_contour[:, 0, 0] -= x0
    local_contour[:, 0, 1] -= y0
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(mask, [local_contour], -1, 255, -1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, _, _, location = cv2.minMaxLoc(distance)
    incenter = np.array(
        [location[0] + x0, location[1] + y0], dtype=np.float32
    )
    if centroid_px is None:
        return incenter
    max_edge_distance = float(np.max(distance))
    if max_edge_distance < 1e-6:
        return incenter

    centroid_local = np.asarray(centroid_px, np.float32) - \
        np.array([x0, y0], np.float32)
    yy, xx = np.indices(distance.shape, dtype=np.float32)
    center_distance = np.sqrt(
        (xx - centroid_local[0]) ** 2 +
        (yy - centroid_local[1]) ** 2
    )
    inside = mask != 0
    if not np.any(inside):
        return incenter
    max_center_distance = max(
        1.0, float(np.max(center_distance[inside]))
    )
    edge_score = distance / max_edge_distance
    center_score = 1.0 - center_distance / max_center_distance
    total_score = (
        config.GRASP_EDGE_CLEARANCE_WEIGHT * edge_score +
        config.GRASP_CENTROID_CLOSENESS_WEIGHT * center_score
    ).astype(np.float32)
    total_score[~inside] = -1.0
    _, _, _, best_location = cv2.minMaxLoc(total_score)
    return np.array(
        [best_location[0] + x0, best_location[1] + y0],
        dtype=np.float32
    )


def _source_x_bounds(width, divider_x, margin, source_side):
    if source_side == "right":
        return min(width - margin, divider_x + margin), width - margin
    return margin, max(margin + 1, divider_x - margin)


def make_piece_mask(warped_bgr, divider_x, source_side="left"):
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    # Low-threshold Canny preserves the outer edge of white and patterned pieces.
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (3, 3), 0),
        config.PIECE_CANNY_LOW, config.PIECE_CANNY_HIGH
    )
    roi = np.zeros_like(edges)
    margin = int(config.PIECE_BORDER_MARGIN_MM * config.WARP_PX_PER_MM)
    source_x0, source_x1 = _source_x_bounds(
        edges.shape[1], divider_x, margin, source_side
    )
    roi[margin:edges.shape[0] - margin, source_x0:source_x1] = 255
    edges = cv2.bitwise_and(edges, roi)
    return edges


def _make_strict_white_mask(warped_bgr, divider_x, source_side="left"):
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    strict_white = cv2.inRange(
        hsv,
        np.array([0, 0, config.PIECE_WHITE_MIN_V], np.uint8),
        np.array([179, config.PIECE_WHITE_MAX_S, 255], np.uint8),
    )
    # Adaptive whiteness score keeps shadowed light-colour pieces:
    # white => high V and low S, orange paper => high S and a low score.
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)
    whiteness = np.clip(value - saturation * 0.65, 0, 255).astype(np.uint8)
    whiteness = cv2.GaussianBlur(whiteness, (5, 5), 0)
    _, adaptive_white = cv2.threshold(
        whiteness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    white = cv2.bitwise_or(strict_white, adaptive_white)
    margin = int(config.PIECE_BORDER_MARGIN_MM * config.WARP_PX_PER_MM)
    roi = np.zeros_like(white)
    source_x0, source_x1 = _source_x_bounds(
        white.shape[1], divider_x, margin, source_side
    )
    roi[margin:white.shape[0] - margin, source_x0:source_x1] = 255
    return cv2.bitwise_and(white, roi)


def _make_paper_difference_mask(
        warped_bgr, divider_x, source_side="left"):
    """Find any object whose LAB colour differs from the orange paper."""
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    margin = int(config.PIECE_BORDER_MARGIN_MM * config.WARP_PX_PER_MM)
    source_x0, source_x1 = _source_x_bounds(
        lab.shape[1], divider_x, margin, source_side
    )
    source = lab[
        margin:lab.shape[0] - margin, source_x0:source_x1
    ]
    if source.size == 0:
        return np.zeros(lab.shape[:2], np.uint8)
    # The orange sheet occupies most of the source area, so the channel medians
    # give a robust paper colour even with up to four pieces present.
    paper_lab = np.median(source.reshape(-1, 3), axis=0).astype(np.float32)
    delta = lab.astype(np.float32) - paper_lab
    distance = np.sqrt(
        delta[:, :, 0] ** 2 * 0.35 +
        delta[:, :, 1] ** 2 +
        delta[:, :, 2] ** 2
    )
    distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
    otsu, adaptive = cv2.threshold(
        distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = max(
        float(otsu), float(config.PAPER_FOREGROUND_LAB_MIN_DISTANCE)
    )
    foreground = np.where(distance >= threshold, 255, 0).astype(np.uint8)
    roi = np.zeros_like(foreground)
    roi[
        margin:foreground.shape[0] - margin, source_x0:source_x1
    ] = 255
    foreground = cv2.bitwise_and(foreground, roi)
    # Opening removes paper noise; a small closing kernel fills pinholes
    # without bridging the physical gap between separate pieces.
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1
    )
    return cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1
    )


def estimate_source_side(warped_bgr, divider_x):
    """Cheaply choose the occupied half before full feature extraction."""
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    height, width = lab.shape[:2]
    margin = int(config.PIECE_BORDER_MARGIN_MM * config.WARP_PX_PER_MM)
    divider_margin = max(
        2, int(round(config.DIVIDER_MAX_THICKNESS_MM *
                     config.WARP_PX_PER_MM))
    )
    valid = np.zeros((height, width), np.uint8)
    valid[margin:height - margin, margin:width - margin] = 255
    valid[:, max(0, divider_x - divider_margin):
          min(width, divider_x + divider_margin + 1)] = 0
    samples = lab[valid != 0]
    if samples.size == 0:
        return "left", 0, 0
    paper_lab = np.median(samples.reshape(-1, 3), axis=0).astype(np.float32)
    delta = lab.astype(np.float32) - paper_lab
    distance = np.sqrt(
        delta[:, :, 0] ** 2 * 0.35 +
        delta[:, :, 1] ** 2 +
        delta[:, :, 2] ** 2
    )
    foreground = np.where(
        distance >= config.PAPER_FOREGROUND_LAB_MIN_DISTANCE, 255, 0
    ).astype(np.uint8)
    foreground = cv2.bitwise_and(foreground, valid)
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    left_score = int(cv2.countNonZero(
        foreground[:, margin:max(margin + 1, divider_x - divider_margin)]
    ))
    right_score = int(cv2.countNonZero(
        foreground[:, min(width, divider_x + divider_margin):width - margin]
    ))
    return (
        "right" if right_score > left_score else "left",
        left_score, right_score
    )


def _refine_contour_from_white(canny_contour, white_mask):
    """Recover a smooth physical boundary inside a Canny candidate ROI."""
    x, y, w, h = cv2.boundingRect(canny_contour)
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1 = min(white_mask.shape[1], x + w + pad)
    y1 = min(white_mask.shape[0], y + h + pad)
    local = white_mask[y0:y1, x0:x1]
    local_contours, _ = cv2.findContours(
        local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not local_contours:
        return canny_contour
    canny_area = max(1.0, abs(cv2.contourArea(canny_contour)))
    candidates = []
    for contour in local_contours:
        area = abs(cv2.contourArea(contour))
        if area < canny_area * 0.35 or area > canny_area * 1.8:
            continue
        shifted = contour.copy()
        shifted[:, 0, 0] += x0
        shifted[:, 0, 1] += y0
        center = np.mean(shifted.reshape(-1, 2), axis=0)
        if cv2.pointPolygonTest(
                canny_contour, (float(center[0]), float(center[1])),
                False) < 0:
            continue
        candidates.append((area, shifted))
    if not candidates:
        return canny_contour
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _contour_center(contour):
    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-6:
        return np.mean(contour.reshape(-1, 2), axis=0)
    return np.array([
        moments["m10"] / moments["m00"],
        moments["m01"] / moments["m00"],
    ], np.float32)


def _same_piece(contour_a, contour_b):
    center_a = _contour_center(contour_a)
    center_b = _contour_center(contour_b)
    area_a = max(1.0, abs(cv2.contourArea(contour_a)))
    area_b = max(1.0, abs(cv2.contourArea(contour_b)))
    area_ratio = max(area_a, area_b) / min(area_a, area_b)
    # A merged contour can contain the centres of two real pieces. Never call
    # contours duplicates unless their areas are also comparable.
    if area_ratio > 1.65:
        return False
    _, _, wa, ha = cv2.boundingRect(contour_a)
    _, _, wb, hb = cv2.boundingRect(contour_b)
    center_distance = float(np.linalg.norm(center_a - center_b))
    # The same physical piece may have a small strict-white core and a larger
    # Canny/LAB outline. Near-identical centres are a duplicate even when the
    # measured areas differ substantially.
    very_close = max(3.0, min(wa, ha, wb, hb) * 0.12)
    if center_distance <= very_close:
        return True
    tolerance = max(5.0, min(wa, ha, wb, hb) * 0.25)
    if center_distance > tolerance:
        return False
    return (
        cv2.pointPolygonTest(
            contour_a, (float(center_b[0]), float(center_b[1])), False) >= 0
        or cv2.pointPolygonTest(
            contour_b, (float(center_a[0]), float(center_a[1])), False) >= 0
    )


def _contains_multiple_existing_centers(contour, existing_contours):
    """Reject one fallback outline that has merged two real piece cores."""
    contained = 0
    for existing in existing_contours:
        center = _contour_center(existing)
        if cv2.pointPolygonTest(
                contour, (float(center[0]), float(center[1])), False) >= 0:
            contained += 1
            if contained >= 2:
                return True
    return False


def _refine_polygon_corners(gray, polygon):
    points = polygon.astype(np.float32).reshape(-1, 1, 2)
    original = points.copy()
    try:
        refined = cv2.cornerSubPix(
            gray, points, (5, 5), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)
        )
        movement = np.linalg.norm(
            refined.reshape(-1, 2) - original.reshape(-1, 2), axis=1
        )
        if float(np.max(movement)) <= 3.5:
            return refined
    except Exception:
        pass
    return original


def _simplify_collinear_vertices(polygon_mm):
    """Repeatedly remove a vertex whose internal angle is nearly 180 deg."""
    points = [np.asarray(point, np.float32) for point in polygon_mm]
    changed = True
    while changed and len(points) > config.PIECE_MIN_VERTICES:
        changed = False
        for index in range(len(points)):
            previous = points[index - 1] - points[index]
            following = points[(index + 1) % len(points)] - points[index]
            denominator = float(np.linalg.norm(previous) *
                                np.linalg.norm(following))
            if denominator < 1e-6:
                continue
            angle = float(np.degrees(np.arccos(np.clip(
                np.dot(previous, following) / denominator, -1.0, 1.0
            ))))
            if angle >= config.COLLINEAR_VERTEX_MIN_ANGLE_DEG:
                del points[index]
                changed = True
                break
    return ensure_ccw(np.asarray(points, np.float32))


def _simplify_to_solver_limit(polygon_mm):
    """Prefer <=5 vertices without rejecting a valid detected piece."""
    points = np.asarray(polygon_mm, np.float32)
    if len(points) <= config.PIECE_SOLVER_PREFERRED_MAX_VERTICES:
        return points
    contour = points.reshape(-1, 1, 2)
    perimeter = cv2.arcLength(contour, True)
    for ratio in (0.012, 0.016, 0.020, 0.025, 0.030, 0.040):
        candidate = cv2.approxPolyDP(
            contour, ratio * perimeter, True
        ).reshape(-1, 2)
        candidate = _simplify_collinear_vertices(candidate)
        if config.PIECE_MIN_VERTICES <= len(candidate) <= \
                config.PIECE_SOLVER_PREFERRED_MAX_VERTICES:
            return ensure_ccw(candidate)
    # Preserve the measured contour if it cannot be simplified safely.
    return points


def detect_pieces(warped_bgr, divider_x, source_side="left"):
    mask = make_piece_mask(warped_bgr, divider_x, source_side)
    white_mask = _make_strict_white_mask(
        warped_bgr, divider_x, source_side
    )
    difference_mask = _make_paper_difference_mask(
        warped_bgr, divider_x, source_side
    )
    canny_contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    white_contours, _ = cv2.findContours(
        white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    difference_contours, _ = cv2.findContours(
        difference_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # Use the full LAB foreground silhouette first. Strict-white regions can
    # vary under illumination, so they are only a fallback.
    contour_entries = []
    for difference_contour in sorted(
            difference_contours, key=cv2.contourArea, reverse=True):
        existing_contours = [entry[0] for entry in contour_entries]
        if _contains_multiple_existing_centers(
                difference_contour, existing_contours):
            continue
        if any(_same_piece(difference_contour, existing)
               for existing in existing_contours):
            continue
        contour_entries.append((difference_contour, 0))
    for canny_contour in sorted(
            canny_contours, key=cv2.contourArea, reverse=True):
        refined = _refine_contour_from_white(canny_contour, white_mask)
        existing_contours = [entry[0] for entry in contour_entries]
        if _contains_multiple_existing_centers(
                refined, existing_contours):
            continue
        if any(_same_piece(refined, existing)
               for existing in existing_contours):
            continue
        contour_entries.append((refined, 1))
    for white_contour in sorted(
            white_contours, key=cv2.contourArea, reverse=True):
        existing_contours = [entry[0] for entry in contour_entries]
        if any(_same_piece(white_contour, existing)
               for existing in existing_contours):
            continue
        contour_entries.append((white_contour, 2))
    px2_to_mm2 = 1.0 / (config.WARP_PX_PER_MM ** 2)
    found = []
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    for contour, source_rank in contour_entries:
        area_mm2 = abs(cv2.contourArea(contour)) * px2_to_mm2
        if not (config.PIECE_MIN_AREA_MM2 <= area_mm2 <=
                config.PIECE_MAX_AREA_MM2):
            continue
        hull_area = abs(cv2.contourArea(cv2.convexHull(contour)))
        solidity = abs(cv2.contourArea(contour)) / max(1.0, hull_area)
        if hull_area <= 1 or solidity < config.PIECE_MIN_SOLIDITY:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon_px = None
        count = 0
        # Continue until the physical solver limit (<=5 vertices). Accepting a
        # transient 6/7-corner approximation made one piece change shape when
        # moved through uneven illumination.
        for epsilon_ratio in (0.010, 0.014, 0.018, 0.022,
                              0.028, 0.035, 0.045, 0.055):
            candidate_polygon = cv2.approxPolyDP(
                contour, epsilon_ratio * perimeter, True
            )
            candidate_count = len(candidate_polygon)
            if config.PIECE_MIN_VERTICES <= candidate_count <= \
                    config.PIECE_SOLVER_PREFERRED_MAX_VERTICES:
                polygon_px = candidate_polygon
                count = candidate_count
                break
        if polygon_px is None:
            continue
        if count < config.PIECE_MIN_VERTICES or count > config.PIECE_MAX_VERTICES:
            continue
        polygon_px = _refine_polygon_corners(gray, polygon_px)
        polygon_px = polygon_px.reshape(-1, 2).astype(np.float32)
        polygon_mm = ensure_ccw(polygon_px / config.WARP_PX_PER_MM)
        polygon_mm = _simplify_collinear_vertices(polygon_mm)
        polygon_mm = _simplify_to_solver_limit(polygon_mm)
        polygon_px = polygon_mm * config.WARP_PX_PER_MM
        center_mm = polygon_centroid(polygon_mm)
        filled_shape = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled_shape, [contour], -1, 255, -1)
        filled_pixels = max(1, int(cv2.countNonZero(filled_shape)))
        white_pixels = int(cv2.countNonZero(
            cv2.bitwise_and(white_mask, filled_shape)
        ))
        white_ratio = white_pixels / float(filled_pixels)
        quality = (
            source_rank * 0.40 +
            (1.0 - min(1.0, white_ratio)) * 1.50 +
            (1.0 - min(1.0, solidity)) * 0.50
        )
        grasp_px = _safe_grasp(
            contour, mask.shape,
            center_mm * config.WARP_PX_PER_MM
        )
        grasp_mm = grasp_px / config.WARP_PX_PER_MM
        hu = hu_descriptor(contour)
        ratios = normalized_edge_ratios(polygon_mm)
        found.append((center_mm[1], center_mm[0], polygon_mm, contour,
                      grasp_mm, center_mm, hu, ratios, quality))
    if len(found) > 4:
        best_subset = None
        best_subset_score = float("inf")
        for subset in itertools.combinations(found, 4):
            subset_score = sum(item[8] for item in subset)
            for first, second in itertools.combinations(subset, 2):
                distance = float(np.linalg.norm(
                    first[5] - second[5]
                ))
                if distance < 10.0:
                    subset_score += (10.0 - distance) * 2.0
            if subset_score < best_subset_score:
                best_subset_score = subset_score
                best_subset = subset
        if best_subset is not None:
            print("PIECE_SELECT,raw={},kept=4,score={:.3f}".format(
                len(found), best_subset_score
            ))
            found = list(best_subset)
    found.sort(key=lambda item: (item[0], item[1]))
    pieces = []
    for piece_id, item in enumerate(found):
        pieces.append(Piece(
            piece_id=piece_id,
            polygon_mm=item[2],
            contour_px=item[3],
            grasp_mm=item[4],
            source_center_mm=item[5],
            hu_moments=item[6],
            edge_ratios=item[7],
        ))
    return pieces, mask
