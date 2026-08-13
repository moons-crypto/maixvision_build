"""Small geometry helpers kept independent from MaixPy."""

import math
import cv2
import numpy as np


def order_quad(points):
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = p[:, 0] + p[:, 1]
    d = p[:, 0] - p[:, 1]
    return np.array(
        [p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]],
        dtype=np.float32,
    )


def polygon_signed_area(poly):
    p = np.asarray(poly, dtype=np.float32)
    return 0.5 * float(
        np.sum(p[:, 0] * np.roll(p[:, 1], -1) -
               np.roll(p[:, 0], -1) * p[:, 1])
    )


def ensure_ccw(poly):
    p = np.asarray(poly, dtype=np.float32)
    # Image coordinates have a downward-positive Y axis. This normalization only
    # needs to be consistent for all pieces.
    return p if polygon_signed_area(p) >= 0 else p[::-1].copy()


def rotation_matrix_deg(angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def transform_polygon(poly, angle_deg, translation):
    r = rotation_matrix_deg(angle_deg)
    return np.asarray(poly, np.float32).dot(r.T) + np.asarray(translation, np.float32)


def directed_angle_deg(vector):
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def align_edge_transform(candidate_a, candidate_b, host_a, host_b,
                         host_centroid=None, gap_mm=0.0):
    """Align candidate A->B to host B->A without reflection."""
    ca = np.asarray(candidate_a, np.float32)
    cb = np.asarray(candidate_b, np.float32)
    ha = np.asarray(host_a, np.float32)
    hb = np.asarray(host_b, np.float32)
    candidate_vec = cb - ca
    host_reverse_vec = ha - hb
    angle = directed_angle_deg(host_reverse_vec) - directed_angle_deg(candidate_vec)
    r = rotation_matrix_deg(angle)
    candidate_mid = (ca + cb) * 0.5
    host_mid = (ha + hb) * 0.5
    translation = host_mid - r.dot(candidate_mid)
    if gap_mm > 0.0:
        edge = hb - ha
        edge_length_value = float(np.linalg.norm(edge))
        if edge_length_value > 1e-6:
            normal = np.array(
                [-edge[1], edge[0]], dtype=np.float32
            ) / edge_length_value
            if host_centroid is not None:
                centroid = np.asarray(host_centroid, np.float32)
                # Select the normal pointing away from the host centroid.
                if float(np.dot(normal, host_mid - centroid)) < 0.0:
                    normal = -normal
            translation = translation + normal * float(gap_mm)
    return angle, translation


def polygon_centroid(poly):
    p = np.asarray(poly, dtype=np.float32)
    m = cv2.moments(p.reshape(-1, 1, 2))
    if abs(m["m00"]) < 1e-6:
        return np.mean(p, axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]],
                    dtype=np.float32)


def polygon_edges(poly):
    p = np.asarray(poly, dtype=np.float32)
    return [(p[i], p[(i + 1) % len(p)]) for i in range(len(p))]


def edge_length(edge):
    return float(np.linalg.norm(np.asarray(edge[1]) - np.asarray(edge[0])))


def rasterized_overlap_area(poly_a, poly_b, px_per_mm=2.0):
    both = np.vstack([poly_a, poly_b])
    lo = np.floor(np.min(both, axis=0) - 2.0)
    hi = np.ceil(np.max(both, axis=0) + 2.0)
    size = np.maximum(4, np.ceil((hi - lo) * px_per_mm).astype(int) + 3)
    if size[0] * size[1] > 4000000:
        return float("inf")
    a = np.zeros((size[1], size[0]), np.uint8)
    b = np.zeros_like(a)
    pa = np.rint((np.asarray(poly_a) - lo) * px_per_mm).astype(np.int32)
    pb = np.rint((np.asarray(poly_b) - lo) * px_per_mm).astype(np.int32)
    cv2.fillPoly(a, [pa], 1)
    cv2.fillPoly(b, [pb], 1)
    # Filled polygons both own their boundary pixels. Erode once so a legitimate
    # shared seam is not mistaken for an area overlap.
    kernel = np.ones((3, 3), np.uint8)
    a_inner = cv2.erode(a, kernel, iterations=1)
    b_inner = cv2.erode(b, kernel, iterations=1)
    overlap_pixels = int(np.count_nonzero((a_inner != 0) & (b_inner != 0)))
    return overlap_pixels / (px_per_mm * px_per_mm)
