"""CPU geometric shape descriptors."""

import cv2
import numpy as np


def hu_descriptor(contour):
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    return (-np.sign(hu) * np.log10(np.abs(hu) + 1e-30)).astype(np.float32)


def normalized_edge_ratios(polygon):
    points = np.asarray(polygon, np.float32).reshape(-1, 2)
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    perimeter = max(1e-6, float(np.sum(lengths)))
    return np.sort(lengths / perimeter).astype(np.float32)


def shape_distance(piece_a, piece_b):
    hu_distance = float(np.mean(np.abs(
        np.asarray(piece_a.hu_moments) - np.asarray(piece_b.hu_moments)
    )))
    a = np.asarray(piece_a.edge_ratios)
    b = np.asarray(piece_b.edge_ratios)
    edge_distance = 1.0
    if len(a) == len(b):
        edge_distance = float(np.mean(np.abs(a - b)))
    return hu_distance + edge_distance * 5.0
