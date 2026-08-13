"""Shared data structures."""

from dataclasses import dataclass
import numpy as np


@dataclass
class PaperResult:
    corners_camera: np.ndarray
    camera_to_paper_px: np.ndarray
    paper_px_to_camera: np.ndarray


@dataclass
class Piece:
    piece_id: int
    polygon_mm: np.ndarray
    contour_px: np.ndarray
    grasp_mm: np.ndarray
    source_center_mm: np.ndarray
    hu_moments: object = None
    edge_ratios: object = None

    @property
    def local_polygon(self):
        return self.polygon_mm - self.source_center_mm

    @property
    def local_grasp(self):
        return self.grasp_mm - self.source_center_mm


@dataclass
class Placement:
    piece_id: int
    rotation_deg: float
    translation_mm: np.ndarray
    polygon_mm: np.ndarray
    target_center_mm: np.ndarray
    target_grasp_mm: np.ndarray


@dataclass
class PuzzleSolution:
    placements: list
    score: float
    rectangle_size_mm: tuple
    search_nodes: int
    complete: bool = True
    placed_count: int = 0
