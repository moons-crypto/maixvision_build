"""Landscape A4 detection and perspective locking."""

import itertools
import cv2
import numpy as np

import config
from geometry import order_quad
from models import PaperResult


def _candidate_from_contour(contour, frame_area, source):
    area = abs(cv2.contourArea(contour))
    ratio = area / float(frame_area)
    if ratio < config.PAPER_MIN_AREA_RATIO or ratio > config.PAPER_MAX_AREA_RATIO:
        return None
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    quad = None
    if source == "DARK":
        quad = order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))
    else:
        for epsilon_ratio in (
            0.010, 0.014, 0.018, 0.022, 0.026,
            0.030, 0.036, 0.044, 0.055, 0.070,
        ):
            approx = cv2.approxPolyDP(
                hull, epsilon_ratio * perimeter, True
            )
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = order_quad(approx.reshape(4, 2))
                break
    if quad is None:
        return None
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    opposite_width_ratio = top / max(1.0, bottom)
    opposite_height_ratio = left / max(1.0, right)
    if not (
        config.PAPER_OPPOSITE_EDGE_RATIO_MIN <= opposite_width_ratio <=
        config.PAPER_OPPOSITE_EDGE_RATIO_MAX and
        config.PAPER_OPPOSITE_EDGE_RATIO_MIN <= opposite_height_ratio <=
        config.PAPER_OPPOSITE_EDGE_RATIO_MAX
    ):
        return None
    width = (top + bottom) * 0.5
    height = (left + right) * 0.5
    if width < 55 or height < 80:
        return None
    expected = max(config.PAPER_W_MM, config.PAPER_H_MM) / \
        min(config.PAPER_W_MM, config.PAPER_H_MM)
    measured = max(width, height) / max(1.0, min(width, height))
    error = abs(measured / expected - 1.0)
    if error > config.PAPER_ASPECT_TOL:
        return None
    rectangularity = min(1.0, area / max(1.0, width * height))
    # Prefer landscape A4. A rotated candidate is retained for diagnostics.
    orientation_penalty = 0.0 if width > height else 0.35
    return quad, ratio * 3.0 + rectangularity - error - orientation_penalty, source


def _refine_corners(gray, corners):
    try:
        points = np.asarray(corners, np.float32).reshape(-1, 1, 2)
        refined = cv2.cornerSubPix(
            gray, points, (7, 7), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.05)
        )
        refined = order_quad(refined.reshape(4, 2))
        if np.max(np.linalg.norm(refined - order_quad(corners), axis=1)) <= 12:
            return refined
    except Exception:
        pass
    return order_quad(corners)


def _line_intersection(first, second):
    """Intersection of two lines represented by (point, unit direction)."""
    p, r = first
    q, s = second
    cross = float(r[0] * s[1] - r[1] * s[0])
    if abs(cross) < 1e-5:
        return None
    delta = q - p
    scale = float(delta[0] * s[1] - delta[1] * s[0]) / cross
    return p + r * scale


def _refine_orange_quad_from_edges(hull, initial_quad):
    """Fit four orange/black boundary lines and intersect adjacent lines."""
    points = np.asarray(hull, np.float32).reshape(-1, 2)
    quad = order_quad(initial_quad).astype(np.float32)
    fitted = []
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length < 20.0:
            return quad
        direction = vector / length
        relative = points - start
        projection = relative.dot(direction)
        distance = np.abs(
            relative[:, 0] * direction[1] -
            relative[:, 1] * direction[0]
        )
        selected = points[
            (projection >= -5.0) & (projection <= length + 5.0) &
            (distance <= config.PAPER_ORANGE_LINE_FIT_DISTANCE_PX)
        ]
        if len(selected) < 2:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(
            selected.reshape(-1, 1, 2), cv2.DIST_HUBER,
            0, 0.01, 0.01
        ).reshape(-1)
        fitted.append((
            np.array([x0, y0], np.float32),
            np.array([vx, vy], np.float32)
        ))
    refined = []
    for index in range(4):
        corner = _line_intersection(fitted[index - 1], fitted[index])
        if corner is None:
            return quad
        refined.append(corner)
    refined = order_quad(np.asarray(refined, np.float32))
    movement = np.linalg.norm(refined - quad, axis=1)
    if float(np.max(movement)) > \
            config.PAPER_ORANGE_CORNER_MAX_REFINEMENT_PX:
        return quad
    if not cv2.isContourConvex(np.rint(refined).astype(np.int32)):
        return quad
    return refined


def _find_a4_orange(frame_bgr):
    """Dedicated orange-paper outline for the black/orange/white scene."""
    h, w = frame_bgr.shape[:2]
    frame_area = float(h * w)
    hsv = cv2.cvtColor(
        cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV
    )
    orange = cv2.inRange(
        hsv,
        np.array([config.PAPER_ORANGE_H_MIN,
                  config.PAPER_ORANGE_S_MIN,
                  config.PAPER_ORANGE_V_MIN], np.uint8),
        np.array([config.PAPER_ORANGE_H_MAX, 255, 255], np.uint8)
    )
    orange = cv2.morphologyEx(
        orange, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    contours, _ = cv2.findContours(
        orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # The black divider may split the orange A4 into two large components.
    # Merge paper-sized components and ignore isolated orange reflections.
    significant = sorted([
        contour for contour in contours
        if cv2.contourArea(contour) >= frame_area *
        config.PAPER_ORANGE_COMPONENT_MIN_AREA_RATIO
    ], key=cv2.contourArea, reverse=True)[
        :config.PAPER_ORANGE_MAX_COMPONENTS
    ]
    if not significant:
        return None, orange, orange, None
    # Test one component and every pair. The true paper is either one connected
    # orange region or two regions split by the black divider. This prevents a
    # third orange reflection on the gantry from enlarging the convex hull.
    best = None
    image_center = np.array([w * 0.5, h * 0.5], np.float32)
    image_diagonal = max(1.0, float(np.hypot(w, h)))
    for count in (1, 2):
        for selected in itertools.combinations(significant, count):
            hull = cv2.convexHull(np.vstack(selected))
            if cv2.contourArea(hull) < frame_area * \
                    config.PAPER_ORANGE_TOTAL_MIN_AREA_RATIO:
                continue
            result = _candidate_from_contour(hull, frame_area, "ORANGE")
            if result is None:
                continue
            center = np.mean(result[0], axis=0)
            center_error = float(np.linalg.norm(
                center - image_center
            )) / image_diagonal
            rank = result[1] - \
                config.PAPER_ORANGE_CENTER_PENALTY * center_error
            if best is None or rank > best[0]:
                best = (rank, hull, result)
    if best is None:
        return None, orange, orange, None
    _, hull, result = best
    corners = _refine_orange_quad_from_edges(hull, result[0])
    # A final sub-pixel pass uses the actual orange/black transition;
    # it is bounded, so the internal black divider cannot pull an outer corner.
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    corners = _refine_corners(gray, corners).astype(np.float32)
    return corners, orange, orange, (corners, result[1] + 1.0, "ORANGE")


def _find_a4_multi(frame_bgr):
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    median_gray = float(np.median(blur))
    canny_low = int(max(15, 0.50 * median_gray))
    canny_high = int(min(240, max(canny_low + 25, 1.50 * median_gray)))
    edges = cv2.Canny(blur, canny_low, canny_high)
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)), iterations=1
    )
    edges = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        result = _candidate_from_contour(contour, h * w, "EDGE")
        if result is not None:
            candidates.append(result)

    # Prefer a closed paper region over a single Canny edge. Sample the table
    # colour in the four image corners and extract the coloured A4 region that
    # differs from it.
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    sample = min(config.TABLE_SAMPLE_SIZE, h // 4, w // 4)
    table_samples = np.concatenate([
        lab[:sample, :sample].reshape(-1, 3),
        lab[:sample, w - sample:w].reshape(-1, 3),
        lab[h - sample:h, :sample].reshape(-1, 3),
        lab[h - sample:h, w - sample:w].reshape(-1, 3),
    ], axis=0)
    table_lab = np.median(table_samples, axis=0).astype(np.float32)
    difference = lab.astype(np.float32) - table_lab
    color_distance = np.sqrt(
        difference[:, :, 0] ** 2 * 0.25 +
        difference[:, :, 1] ** 2 +
        difference[:, :, 2] ** 2
    )
    color_distance = np.clip(color_distance, 0, 255).astype(np.uint8)
    otsu, paper_diff = cv2.threshold(
        color_distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if otsu < config.TABLE_COLOR_MIN_DIFF:
        _, paper_diff = cv2.threshold(
            color_distance, config.TABLE_COLOR_MIN_DIFF,
            255, cv2.THRESH_BINARY
        )
    paper_diff = cv2.morphologyEx(
        paper_diff, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (41, 11)), iterations=2
    )
    paper_diff = cv2.morphologyEx(
        paper_diff, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1
    )
    diff_contours, _ = cv2.findContours(
        paper_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in diff_contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if x <= 2 and y <= 2 and x + cw >= w - 2 and y + ch >= h - 2:
            continue
        result = _candidate_from_contour(contour, h * w, "LAB")
        if result is not None:
            candidates.append((result[0], result[1] + 0.50, result[2]))

    # Orange and other vivid paper normally has much higher saturation than the
    # table. Saturation OTSU is independent from LAB table sampling and provides
    # another useful candidate for cross-method consensus.
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, saturated = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    saturated = cv2.morphologyEx(
        saturated, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3)), iterations=2
    )
    sat_contours, _ = cv2.findContours(
        saturated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in sat_contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if x <= 2 and y <= 2 and x + cw >= w - 2 and y + ch >= h - 2:
            continue
        result = _candidate_from_contour(contour, h * w, "SAT")
        if result is not None:
            candidates.append((result[0], result[1] + 0.35, result[2]))

    # Black matte A4 on a coloured/light table: merge across the white divider
    # and white pieces, then recover the outer paper silhouette.
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(
        hsv,
        np.array([0, 0, 0], np.uint8),
        np.array([179, config.PAPER_DARK_MAX_S, config.PAPER_DARK_MAX_V],
                 np.uint8),
    )
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)), iterations=2
    )
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1
    )
    dark_contours, _ = cv2.findContours(
        dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in dark_contours:
        result = _candidate_from_contour(contour, h * w, "DARK")
        if result is not None:
            candidates.append((result[0], result[1] + 0.30, result[2]))
    if not candidates:
        return None, edges, dark, None
    # Score all methods together. Agreement between two independent methods is
    # stronger evidence than a hard-coded preference for either colour or edge.
    ranked = []
    for index, candidate in enumerate(candidates):
        corners, base_score, source = candidate
        adjusted = float(base_score)
        best_partner = None
        best_distance = float("inf")
        for other_index, other in enumerate(candidates):
            if other_index == index or other[2] == source:
                continue
            distance = float(np.mean(np.linalg.norm(
                corners - other[0], axis=1
            )))
            if distance < best_distance:
                best_distance = distance
                best_partner = other
        if best_distance <= config.PAPER_CONSENSUS_DISTANCE_PX:
            agreement = 1.0 - best_distance / \
                config.PAPER_CONSENSUS_DISTANCE_PX
            adjusted += config.PAPER_CONSENSUS_BONUS * agreement
        ranked.append((adjusted, candidate, best_partner, best_distance))
    ranked.sort(key=lambda item: item[0], reverse=True)
    adjusted, best, partner, partner_distance = ranked[0]

    corners = best[0]
    source = best[2]
    if partner is not None and \
            partner_distance <= config.PAPER_CONSENSUS_DISTANCE_PX:
        # Region silhouette is stable; Canny gives a sharp edge. Weighted fusion
        # suppresses a local defect present in only one of them.
        region = best if best[2] in ("LAB", "DARK", "SAT") else partner
        edge = best if best[2] == "EDGE" else partner
        if region[2] in ("LAB", "DARK", "SAT") and edge[2] == "EDGE":
            corners = region[0] * 0.65 + edge[0] * 0.35
            source = "FUSED"
    if source == "EDGE":
        corners = _refine_corners(blur, corners)
    corners = order_quad(corners).astype(np.float32)
    result = (corners, adjusted, source)
    return corners, edges, dark, result


def _find_a4_canny_like_e(frame_bgr):
    """Canny-first detector ported from e_improved.py."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    median_gray = float(np.median(blur))
    low = int(max(0, 0.50 * median_gray))
    high = int(min(255, max(low + 1, 1.50 * median_gray)))
    edges = cv2.Canny(blur, low, high)
    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    )
    closed = cv2.dilate(
        closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=1
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    frame_area = h * w
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < \
                config.PAPER_MIN_AREA_RATIO * frame_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.020 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_quad(approx.reshape(4, 2))
        candidate = _candidate_from_contour(
            quad.astype(np.float32).reshape(-1, 1, 2),
            frame_area, "CANNY"
        )
        if candidate is not None:
            return candidate[0], edges, closed, candidate
    return None, edges, closed, None


def _find_a4_otsu_like_e(frame_bgr):
    """Saturation-OTSU fallback ported from e_improved.py."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mask = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3))
    )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    frame_area = h * w
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < \
                config.PAPER_MIN_AREA_RATIO * frame_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_quad(approx.reshape(4, 2))
        candidate = _candidate_from_contour(
            quad.astype(np.float32).reshape(-1, 1, 2),
            frame_area, "OTSU"
        )
        if candidate is not None:
            return candidate[0], mask, mask, candidate
    return None, mask, mask, None


def find_a4(frame_bgr):
    """Orange-paper first; saturation/Canny remain emergency fallbacks."""
    orange = _find_a4_orange(frame_bgr)
    if orange[0] is not None:
        return orange
    if config.PAPER_DETECT_MODE == "otsu_first":
        primary = _find_a4_otsu_like_e(frame_bgr)
        if primary[0] is not None:
            return primary
        return _find_a4_canny_like_e(frame_bgr)
    primary = _find_a4_canny_like_e(frame_bgr)
    if primary[0] is not None:
        return primary
    return _find_a4_otsu_like_e(frame_bgr)


class PaperLocker:
    def __init__(self):
        self.samples = []
        self.result = None

    @property
    def locked(self):
        return self.result is not None

    def reset(self):
        self.samples = []
        self.result = None

    def update(self, corners):
        if self.locked:
            return self.result
        if corners is None:
            self.samples = self.samples[-2:]
            return None
        q = np.asarray(corners, np.float32)
        if self.samples:
            reference = np.median(np.stack(self.samples), axis=0)
            jump = np.max(np.linalg.norm(q - reference, axis=1))
            if jump > config.PAPER_MAX_CORNER_JUMP_PX:
                self.samples = [q]
                return None
        self.samples.append(q)
        self.samples = self.samples[-config.PAPER_LOCK_FRAMES:]
        if len(self.samples) < config.PAPER_LOCK_FRAMES:
            return None
        stable = np.median(np.stack(self.samples), axis=0).astype(np.float32)
        top_width = float(np.linalg.norm(stable[1] - stable[0]))
        left_height = float(np.linalg.norm(stable[3] - stable[0]))
        warp_source = stable
        if left_height > top_width:
            # Portrait A4 -> canonical landscape coordinates. Physical top
            # half maps to canonical left; physical bottom maps to right.
            warp_source = stable[[1, 2, 3, 0]]
        dst = np.array(
            [[0, 0], [config.WARP_W - 1, 0],
             [config.WARP_W - 1, config.WARP_H - 1],
             [0, config.WARP_H - 1]], np.float32
        )
        h_matrix = cv2.getPerspectiveTransform(warp_source, dst)
        if abs(float(np.linalg.det(h_matrix))) < 1e-9:
            self.samples = []
            return None
        self.result = PaperResult(
            stable, h_matrix, np.linalg.inv(h_matrix)
        )
        return self.result


def warp_paper(frame_bgr, paper_result):
    return cv2.warpPerspective(
        frame_bgr, paper_result.camera_to_paper_px,
        (config.WARP_W, config.WARP_H)
    )
