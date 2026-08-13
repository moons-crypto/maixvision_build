"""Exhaustive edge enumeration plus backtracking for at most four pieces."""

import math
import cv2
import numpy as np

import config
from geometry import (
    align_edge_transform,
    edge_length,
    ensure_ccw,
    polygon_edges,
    polygon_centroid,
    rasterized_overlap_area,
    rotation_matrix_deg,
    transform_polygon,
)
from models import Placement, PuzzleSolution


def _canonical_angle(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


class BacktrackingPuzzleSolver:
    def __init__(self):
        self.nodes = 0
        self.complete = []
        self.pieces = {}
        self.best_partial = None
        self.rectangle_candidates = []
        self.search_variant = 0
        self.node_limit = config.MAX_SEARCH_NODES
        self.edge_tolerance = config.EDGE_LENGTH_TOL_MM
        # Kept within a single solve() call for recursive backtracking. Cleared
        # at the start of each solve() to avoid cross-variant cache poisoning.
        self.failed_states = set()
        self.cache_hits = 0
        self.concave_pentagon_ids = set()

    def solve(self, pieces, divider_x_mm, search_variant=0,
              source_side="left"):
        if not 1 <= len(pieces) <= 4:
            return None
        self.nodes = 0
        self.complete = []
        self.best_partial = None
        self.cache_hits = 0
        self.failed_states.clear()
        self.search_variant = int(search_variant)
        self.node_limit = min(
            config.SOLVER_MAX_NODE_LIMIT,
            config.SOLVER_INITIAL_NODE_LIMIT +
            self.search_variant * config.SOLVER_NODE_GROWTH
        )
        self.edge_tolerance = min(
            config.SOLVER_MAX_EDGE_TOL_MM,
            config.EDGE_LENGTH_TOL_MM +
            (self.search_variant // 3) * 3.0
        )
        self.pieces = {p.piece_id: p for p in pieces}
        self.concave_pentagon_ids = {
            p.piece_id for p in pieces
            if len(p.local_polygon) == 5 and
            any(angle > 180.0 + config.CONCAVE_ANGLE_MIN_EXCESS_DEG
                for angle in self._internal_angles(p.local_polygon))
        }
        self.rectangle_candidates = self._rectangle_candidates_from_area(pieces)

        # The largest piece is a stable root. Its local pose is fixed; a global
        # rigid transform is applied after the best rectangle is selected.
        has_concave_pentagon = bool(self.concave_pentagon_ids)
        roots = sorted(
            pieces,
            key=lambda p: (
                0 if has_concave_pentagon and
                p.piece_id in self.concave_pentagon_ids else 1,
                -abs(cv2.contourArea(
                    p.local_polygon.reshape(-1, 1, 2)
                ))
            )
        )
        root = roots[self.search_variant % len(roots)]
        placed = {
            root.piece_id: {
                "angle": 0.0,
                "translation": np.zeros(2, np.float32),
                "polygon": root.local_polygon.copy(),
            }
        }
        remaining = set(self.pieces) - {root.piece_id}
        self._search(placed, remaining, 0.0)
        if not self.complete:
            self._try_fourth_piece_from_combined_outline()
        is_complete = bool(self.complete)
        if is_complete:
            self.complete.sort(key=lambda item: item[0])
            score, placed_best, rectangle = self.complete[0]
        elif self.best_partial is not None:
            score, placed_best, rectangle = self.best_partial
        else:
            return None
        normalized, size = self._normalize_to_target(
            placed_best, rectangle, divider_x_mm, source_side,
            apply_final_gap=is_complete
        )
        if normalized is None:
            return None
        placements = []
        for piece_id in sorted(normalized):
            state = normalized[piece_id]
            piece = self.pieces[piece_id]
            r = rotation_matrix_deg(state["angle"])
            target_grasp = r.dot(piece.local_grasp) + state["translation"]
            target_center = state["translation"].copy()
            placements.append(Placement(
                piece_id=piece_id,
                rotation_deg=_canonical_angle(state["angle"]),
                translation_mm=state["translation"],
                polygon_mm=state["polygon"],
                target_center_mm=target_center,
                target_grasp_mm=target_grasp,
            ))
        return PuzzleSolution(
            placements, score, size, self.nodes,
            complete=is_complete, placed_count=len(placements)
        )

    @staticmethod
    def _rectangle_candidates_from_area(pieces):
        total_area = sum(
            abs(cv2.contourArea(p.local_polygon.reshape(-1, 1, 2)))
            for p in pieces
        )
        edge_lengths = []
        for piece in pieces:
            edge_lengths.extend(
                edge_length(edge) for edge in polygon_edges(
                    piece.local_polygon
                )
            )
        candidates = []
        longest_edges = sorted(edge_lengths, reverse=True)[:4]
        shortest_edge = min(edge_lengths) if edge_lengths else 0.0
        # Measured long edges are evaluated first. The one-millimetre grid is
        # retained as fallback because an exterior piece edge can be only a
        # segment of a rectangle side, not necessarily the whole side.
        long_hypotheses = longest_edges + list(np.arange(
            config.TARGET_MIN_LONG_MM, config.TARGET_MAX_LONG_MM + 0.1, 1.0
        ))
        gap_expansion = config.TARGET_GAP_DIMENSION_MARGIN_MM
        for base_long_side in long_hypotheses:
            if base_long_side <= 1e-6:
                continue
            base_short_side = total_area / base_long_side
            long_side = base_long_side + gap_expansion
            short_side = base_short_side + gap_expansion
            if shortest_edge > 0 and \
                    min(long_side, short_side) < shortest_edge * 1.5:
                continue
            if config.TARGET_MIN_LONG_MM - gap_expansion - 5 <= long_side <= \
                    config.TARGET_MAX_LONG_MM + gap_expansion + 5 and \
                    config.TARGET_MIN_SHORT_MM - gap_expansion - 5 <= \
                    short_side <= \
                    config.TARGET_MAX_SHORT_MM + gap_expansion + 5:
                edge_bonus = min(
                    min(abs(long_side - length),
                        abs(short_side - length))
                    for length in longest_edges
                ) if longest_edges else 99.0
                locked = edge_bonus <= config.RECTANGLE_EDGE_LOCK_TOL_MM
                candidates.append(
                    (0 if locked else 1, float(edge_bonus),
                     float(long_side), float(short_side))
                )
        candidates.sort(key=lambda item: (item[0], item[1]))
        unique = []
        for _, _, long_side, short_side in candidates:
            key = (round(long_side, 1), round(short_side, 1))
            if key not in unique:
                unique.append(key)
        return unique[:config.RECTANGLE_CANDIDATE_LIMIT]

    def _search(self, placed, remaining, seam_error):
        if self.nodes >= self.node_limit or \
                len(self.complete) >= config.MAX_SOLUTIONS:
            return False
        state_signature = self._state_signature(placed, remaining)
        if state_signature in self.failed_states:
            self.cache_hits += 1
            return True
        complete_before = len(self.complete)
        self.nodes += 1
        self._update_best_partial(placed, seam_error)
        if not remaining:
            evaluated = self._evaluate_complete(placed, seam_error)
            if evaluated is not None:
                self.complete.append(evaluated)
            else:
                self.failed_states.add(state_signature)
            return True

        # Build every feasible next placement first, then search in descending
        # likelihood. This changes only traversal order; lower-probability
        # candidates remain available for exhaustive backtracking.
        next_candidates = []
        for next_id in remaining:
            piece = self.pieces[next_id]
            seen_poses = set()
            for host_id, host_state in placed.items():
                host_edges = polygon_edges(host_state["polygon"])
                host_angles = self._internal_angles(host_state["polygon"])
                for host_edge_index, host_edge in enumerate(host_edges):
                    host_len = edge_length(host_edge)
                    if host_len < config.MIN_SHARED_EDGE_MM:
                        continue
                    candidate_edges = polygon_edges(piece.local_polygon)
                    candidate_angles = self._internal_angles(
                        piece.local_polygon
                    )
                    for candidate_edge_index, candidate_edge in enumerate(
                            candidate_edges):
                        five_angle_mode = (
                            len(self.pieces[host_id].local_polygon) == 5 or
                            len(piece.local_polygon) == 5
                        )
                        candidate_len = edge_length(candidate_edge)
                        length_error = abs(host_len - candidate_len)
                        if length_error > self.edge_tolerance:
                            continue
                        if not self._angles_compatible(
                                host_angles, host_edge_index,
                                candidate_angles, candidate_edge_index,
                                five_angle_mode):
                            continue
                        angle, translation = align_edge_transform(
                            candidate_edge[0], candidate_edge[1],
                            host_edge[0], host_edge[1],
                            polygon_centroid(host_state["polygon"]),
                            config.PIECE_ASSEMBLY_GAP_MM
                        )
                        key = (
                            int(round(angle * 10)),
                            int(round(translation[0] * 2)),
                            int(round(translation[1] * 2)),
                        )
                        if key in seen_poses:
                            continue
                        seen_poses.add(key)
                        polygon = transform_polygon(
                            piece.local_polygon, angle, translation
                        )
                        if five_angle_mode:
                            five_angle_error, junction_overflow, \
                                concave_junction = \
                                self._multi_piece_junction_error(
                                    host_edge, polygon,
                                    candidate_edge_index, placed, piece,
                                    remaining - {next_id}
                                )
                        else:
                            five_angle_error = 0.0
                            junction_overflow = False
                            concave_junction = False
                        if junction_overflow:
                            continue
                        if self._overlaps_existing(polygon, placed):
                            continue
                        if not self._fits_target_rectangle(
                                polygon, placed):
                            continue
                        state = {
                            "angle": angle,
                            "translation": np.asarray(
                                translation, np.float32
                            ),
                            "polygon": polygon,
                        }
                        priority = self._candidate_priority(
                            polygon, placed, length_error,
                            min(host_len, candidate_len),
                            len(remaining) - 1, five_angle_error
                        )
                        angle_group = 0 if concave_junction else 1
                        next_candidates.append((
                            angle_group, five_angle_error, priority,
                            next_id, state, length_error
                        ))
        # Each trial keeps probability as the primary key but rotates the
        # near-equal/tied traversal order and root piece.
        next_candidates.sort(key=lambda item: (
            item[0],
            round(item[1], 2),
            round(item[2], 3),
            (item[3] + self.search_variant) % max(1, len(self.pieces)),
            round(float(item[4]["angle"]) +
                  self.search_variant * 37.0, 1) % 360.0,
        ))
        fully_searched = True
        for _, _, _, next_id, state, length_error in next_candidates:
            placed[next_id] = state
            child_fully_searched = self._search(
                placed, remaining - {next_id},
                seam_error + length_error
            )
            del placed[next_id]
            if not child_fully_searched:
                fully_searched = False
            if self.nodes >= self.node_limit or \
                    len(self.complete) >= config.MAX_SOLUTIONS:
                return False
        if fully_searched and len(self.complete) == complete_before:
            self.failed_states.add(state_signature)
        return fully_searched

    def _state_signature(self, placed, remaining):
        """Quantized pose signature for persistent failed-branch pruning."""
        poses = []
        for piece_id, state in sorted(placed.items()):
            poses.append((
                int(piece_id),
                int(round(_canonical_angle(state["angle"]) * 2.0)),
                int(round(float(state["translation"][0]) * 2.0)),
                int(round(float(state["translation"][1]) * 2.0)),
            ))
        return (
            int(round(self.edge_tolerance * 2.0)),
            tuple(sorted(int(piece_id) for piece_id in remaining)),
            tuple(poses),
        )

    def _fits_target_rectangle(self, candidate_polygon, placed):
        polygons = [state["polygon"] for state in placed.values()]
        polygons.append(candidate_polygon)
        points = np.vstack(polygons).astype(np.float32)
        rectangle = cv2.minAreaRect(points)
        short_side, long_side = sorted([
            float(rectangle[1][0]), float(rectangle[1][1])
        ])
        tolerance = 4.0
        if self.rectangle_candidates:
            return any(
                short_side <= target_short + tolerance and
                long_side <= target_long + tolerance
                for target_long, target_short in self.rectangle_candidates
            )
        return (
            short_side <= config.TARGET_MAX_SHORT_MM +
            config.TARGET_GAP_DIMENSION_MARGIN_MM + tolerance and
            long_side <= config.TARGET_MAX_LONG_MM +
            config.TARGET_GAP_DIMENSION_MARGIN_MM + tolerance
        )

    def _candidate_priority(self, candidate_polygon, placed, length_error,
                            shared_length,
                            remaining_after=0, five_angle_error=0.0):
        """Lower score means a more likely partial assembly."""
        polygons = [state["polygon"] for state in placed.values()]
        polygons.append(candidate_polygon)
        points = np.vstack(polygons).astype(np.float32)
        rect = cv2.minAreaRect(points)
        rect_area = max(1.0, float(rect[1][0] * rect[1][1]))
        piece_area = sum(
            abs(cv2.contourArea(poly.reshape(-1, 1, 2)))
            for poly in polygons
        )
        empty_ratio = max(0.0, rect_area - piece_area) / rect_area
        short_side, long_side = sorted([
            float(rect[1][0]), float(rect[1][1])
        ])
        target_fit_penalty = 0.0
        if self.rectangle_candidates:
            fit_scores = []
            for target_long, target_short in self.rectangle_candidates:
                overflow = (
                    max(0.0, long_side - target_long) +
                    max(0.0, short_side - target_short)
                )
                # Once two or more pieces are present, favour a union whose
                # bounding rectangle is already being filled rather than a long
                # sparse chain.
                fit_scores.append(
                    overflow * 100.0 + empty_ratio * 12.0
                )
            target_fit_penalty = min(fit_scores)
        else:
            target_fit_penalty = empty_ratio * 12.0
        normalized_length_error = length_error / max(10.0, shared_length)
        outline_penalty = self._partial_outline_penalty(
            polygons, remaining_after
        )
        # Rectangle feasibility/fill is primary. Seam accuracy only orders
        # candidates with similar rectangle potential.
        return (
            target_fit_penalty +
            normalized_length_error * 2.5 -
            min(shared_length, 120.0) / 240.0 +
            outline_penalty +
            (five_angle_error / 10.0) *
            config.FIVE_VERTEX_ANGLE_WEIGHT
        )

    def _multi_piece_junction_error(
            self, host_edge, candidate_polygon, candidate_edge_index,
            placed, candidate_piece, remaining_ids):
        """Accumulate angles from two or three pieces sharing one vertex."""
        candidate_angles = self._internal_angles(candidate_polygon)
        candidate_indices = [
            (candidate_edge_index + 1) % len(candidate_polygon),
            candidate_edge_index,
        ]
        endpoint_errors = []
        overflow = False
        concave_junction = False
        for point, candidate_vertex in zip(host_edge, candidate_indices):
            total_angle = candidate_angles[candidate_vertex]
            has_reflex_five = (
                candidate_piece.piece_id in self.concave_pentagon_ids and
                candidate_angles[candidate_vertex] > 180.0
            )
            for piece_id, state in placed.items():
                polygon = state["polygon"]
                distances = np.linalg.norm(polygon - point, axis=1)
                vertex_index = int(np.argmin(distances))
                if float(distances[vertex_index]) > \
                        config.JUNCTION_VERTEX_MATCH_MM:
                    continue
                placed_angle = self._internal_angles(polygon)[vertex_index]
                total_angle += placed_angle
                if piece_id in self.concave_pentagon_ids and \
                        placed_angle > 180.0:
                    has_reflex_five = True
            if total_angle > 360.0 + config.FIVE_VERTEX_360_TOL_DEG:
                overflow = True
            # Only penalise the amount by which the junction exceeds 360°.
            # A sum below 360° is a valid intermediate state — remaining
            # pieces will supply the missing angle at that vertex later.
            if not has_reflex_five:
                continue
            concave_junction = True
            # The aligned candidate and host already contribute two pieces.
            # Try either closing now or adding one vertex from a third piece.
            available_angles = []
            for piece_id in remaining_ids:
                available_angles.extend(
                    self._internal_angles(self.pieces[piece_id].local_polygon)
                )
            best_error = abs(360.0 - total_angle)
            for extra_angle in available_angles:
                best_error = min(
                    best_error,
                    abs(360.0 - total_angle - extra_angle)
                )
            endpoint_errors.append(best_error)
        return (
            min(endpoint_errors) if endpoint_errors else 180.0,
            overflow,
            concave_junction
        )

    @staticmethod
    def _partial_outline_penalty(polygons, remaining_count):
        """Soft version of outer-edge/90-degree feasibility monitoring."""
        all_points = np.vstack(polygons)
        ppm = 1.0
        low = np.floor(np.min(all_points, axis=0) - 2.0)
        high = np.ceil(np.max(all_points, axis=0) + 2.0)
        size = np.maximum(5, np.ceil(high - low).astype(int) + 3)
        if int(size[0] * size[1]) > 300000:
            return 0.0
        mask = np.zeros((size[1], size[0]), np.uint8)
        for polygon in polygons:
            points = np.rint(
                (np.asarray(polygon) - low) * ppm
            ).astype(np.int32)
            cv2.fillPoly(mask, [points], 255)
        bridge_radius = max(
            1, int(math.ceil(config.PIECE_ASSEMBLY_GAP_MM * ppm))
        )
        bridge_size = bridge_radius * 2 + 1
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (bridge_size, bridge_size)
            ),
            iterations=1
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return 0.0
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        outline = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        ).reshape(-1, 2).astype(np.float32)
        edge_excess = max(
            0, len(outline) - 2 * int(remaining_count) - 4
        )
        bad_angles = 0
        for index in range(len(outline)):
            previous = outline[index - 1] - outline[index]
            following = outline[(index + 1) % len(outline)] - outline[index]
            denominator = float(np.linalg.norm(previous) *
                                np.linalg.norm(following))
            if denominator < 1e-6:
                continue
            angle = float(np.degrees(np.arccos(np.clip(
                np.dot(previous, following) / denominator, -1.0, 1.0
            ))))
            if min(abs(angle - 90.0), abs(angle - 180.0)) > 3.0:
                bad_angles += 1
        return config.PARTIAL_OUTLINE_WEIGHT * (
            edge_excess + bad_angles * 0.5
        )

    @staticmethod
    def _internal_angles(polygon):
        points = np.asarray(polygon, np.float32)
        signed_twice_area = float(np.sum(
            points[:, 0] * np.roll(points[:, 1], -1) -
            np.roll(points[:, 0], -1) * points[:, 1]
        ))
        orientation = 1.0 if signed_twice_area >= 0.0 else -1.0
        result = []
        for index in range(len(points)):
            previous = points[index - 1] - points[index]
            following = points[(index + 1) % len(points)] - points[index]
            denominator = max(
                1e-6, float(np.linalg.norm(previous) *
                            np.linalg.norm(following))
            )
            cosine = float(np.dot(previous, following) / denominator)
            basic_angle = float(np.degrees(np.arccos(
                np.clip(cosine, -1.0, 1.0)
            )))
            incoming = points[index] - points[index - 1]
            outgoing = points[(index + 1) % len(points)] - points[index]
            turn_cross = float(
                incoming[0] * outgoing[1] -
                incoming[1] * outgoing[0]
            )
            is_reflex = turn_cross * orientation < 0.0
            result.append(360.0 - basic_angle if is_reflex else basic_angle)
        return result

    @staticmethod
    def _angles_compatible(host_angles, host_edge_index,
                           candidate_angles, candidate_edge_index,
                           five_angle_mode=False):
        # Candidate edge is reversed onto the host edge. At both seam endpoints
        # the occupied interior angles cannot already exceed a half-plane.
        host_start = host_angles[host_edge_index]
        host_end = host_angles[(host_edge_index + 1) % len(host_angles)]
        candidate_start = candidate_angles[candidate_edge_index]
        candidate_end = candidate_angles[
            (candidate_edge_index + 1) % len(candidate_angles)
        ]
        first_sum = host_start + candidate_end
        second_sum = host_end + candidate_start
        if not five_angle_mode:
            # Original path for triangles/quadrilaterals and other ordinary
            # matches: the two occupied angles must fit a half-plane.
            tolerance = 28.0
            return (
                first_sum <= 180.0 + tolerance and
                second_sum <= 180.0 + tolerance
            )
        # Five-sided mode: a junction may be completed by a third piece later,
        # so a subtotal such as 240/270 degrees remains feasible.
        internal_tolerance = config.FIVE_VERTEX_360_TOL_DEG
        return (
            first_sum <= 360.0 + internal_tolerance and
            second_sum <= 360.0 + internal_tolerance
        )

    def _update_best_partial(self, placed, seam_error):
        if len(placed) < 2:
            return
        polygons = [state["polygon"] for state in placed.values()]
        points = np.vstack(polygons).astype(np.float32)
        rectangle = cv2.minAreaRect(points)
        rect_area = max(1.0, float(rectangle[1][0] * rectangle[1][1]))
        piece_area = sum(
            abs(cv2.contourArea(poly.reshape(-1, 1, 2)))
            for poly in polygons
        )
        empty_ratio = max(0.0, rect_area - piece_area) / rect_area
        # Placing one additional piece dominates modest compactness differences.
        score = (len(self.pieces) - len(placed)) * 1000.0 + \
            empty_ratio * 100.0 + seam_error
        if self.best_partial is None or score < self.best_partial[0]:
            copied = {
                pid: {
                    "angle": state["angle"],
                    "translation": state["translation"].copy(),
                    "polygon": state["polygon"].copy(),
                }
                for pid, state in placed.items()
            }
            self.best_partial = (score, copied, rectangle)

    def _try_fourth_piece_from_combined_outline(self):
        """Keep a correct three-piece assembly fixed and attach only piece 4.

        The union outline may contain a long edge assembled from multiple
        collinear piece edges, so matching against it can succeed when matching
        only individual piece edges failed.
        """
        if self.best_partial is None:
            return
        _, placed, _ = self.best_partial
        if len(placed) != 3 or len(self.pieces) != 4:
            return
        missing_ids = set(self.pieces) - set(placed)
        if len(missing_ids) != 1:
            return
        missing_id = next(iter(missing_ids))
        missing_piece = self.pieces[missing_id]

        polygons = [state["polygon"] for state in placed.values()]
        all_points = np.vstack(polygons)
        ppm = config.SOLVER_RASTER_PX_PER_MM
        low = np.floor(np.min(all_points, axis=0) - 3.0)
        high = np.ceil(np.max(all_points, axis=0) + 3.0)
        size = np.maximum(
            8, np.ceil((high - low) * ppm).astype(int) + 5
        )
        union = np.zeros((size[1], size[0]), np.uint8)
        for polygon in polygons:
            polygon_px = np.rint(
                (polygon - low) * ppm
            ).astype(np.int32)
            cv2.fillPoly(union, [polygon_px], 255)
        # Pieces intentionally have a physical GAP and are therefore separate
        # connected components in the raster mask. Bridge only that known gap
        # while extracting the three-piece outer outline for piece-4 fitting;
        # actual placement coordinates and final validation keep the gap.
        bridge_radius = max(
            1, int(math.ceil(config.PIECE_ASSEMBLY_GAP_MM * ppm))
        )
        bridge_size = bridge_radius * 2 + 1
        union = cv2.morphologyEx(
            union, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (bridge_size, bridge_size)
            ),
            iterations=1
        )
        contours, _ = cv2.findContours(
            union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return
        outline_px = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(outline_px, True)
        outline_px = cv2.approxPolyDP(
            outline_px, 0.010 * perimeter, True
        ).reshape(-1, 2)
        outline_mm = ensure_ccw(
            outline_px.astype(np.float32) / ppm + low
        )
        outline_edges = polygon_edges(outline_mm)
        missing_edges = polygon_edges(missing_piece.local_polygon)

        candidates = []
        seen = set()
        for outline_edge in outline_edges:
            outline_length = edge_length(outline_edge)
            if outline_length < config.MIN_SHARED_EDGE_MM:
                continue
            for missing_edge in missing_edges:
                missing_length = edge_length(missing_edge)
                length_error = abs(outline_length - missing_length)
                if length_error > 22.0:
                    continue
                angle, translation = align_edge_transform(
                    missing_edge[0], missing_edge[1],
                    outline_edge[0], outline_edge[1],
                    polygon_centroid(outline_mm),
                    config.PIECE_ASSEMBLY_GAP_MM
                )
                key = (
                    int(round(angle * 10)),
                    int(round(translation[0] * 2)),
                    int(round(translation[1] * 2)),
                )
                if key in seen:
                    continue
                seen.add(key)
                polygon = transform_polygon(
                    missing_piece.local_polygon, angle, translation
                )
                if self._overlaps_existing(polygon, placed):
                    continue
                trial = {
                    pid: {
                        "angle": state["angle"],
                        "translation": state["translation"].copy(),
                        "polygon": state["polygon"].copy(),
                    }
                    for pid, state in placed.items()
                }
                trial[missing_id] = {
                    "angle": angle,
                    "translation": np.asarray(translation, np.float32),
                    "polygon": polygon,
                }
                evaluated = self._evaluate_complete(trial, length_error)
                if evaluated is not None:
                    candidates.append(evaluated)
        if candidates:
            candidates.sort(key=lambda item: item[0])
            self.complete.append(candidates[0])

    def _compatible_pair_count(self, piece_id, placed):
        piece_lengths = [
            edge_length(e) for e in polygon_edges(
                self.pieces[piece_id].local_polygon
            )
        ]
        count = 0
        for state in placed.values():
            for edge in polygon_edges(state["polygon"]):
                length = edge_length(edge)
                count += sum(
                    abs(length - other) <= self.edge_tolerance
                    for other in piece_lengths
                )
        return count

    @staticmethod
    def _overlaps_existing(candidate_polygon, placed):
        for state in placed.values():
            overlap = rasterized_overlap_area(
                candidate_polygon, state["polygon"],
                config.SOLVER_RASTER_PX_PER_MM
            )
            if overlap > config.OVERLAP_TOL_MM2:
                return True
        return False

    def _evaluate_complete(self, placed, seam_error):
        all_points = np.vstack([s["polygon"] for s in placed.values()])
        rect = cv2.minAreaRect(all_points.astype(np.float32))
        width, height = sorted([float(rect[1][0]), float(rect[1][1])])
        gap_margin = config.TARGET_GAP_DIMENSION_MARGIN_MM
        if not (
            config.TARGET_MIN_SHORT_MM - gap_margin - 6 <= width <=
            config.TARGET_MAX_SHORT_MM + gap_margin + 6 and
            config.TARGET_MIN_LONG_MM - gap_margin - 6 <= height <=
            config.TARGET_MAX_LONG_MM + gap_margin + 6
        ):
            return None

        box = cv2.boxPoints(rect)
        lo = np.floor(np.min(np.vstack([all_points, box]), axis=0) - 2)
        hi = np.ceil(np.max(np.vstack([all_points, box]), axis=0) + 2)
        ppm = config.SOLVER_RASTER_PX_PER_MM
        size = np.maximum(4, np.ceil((hi - lo) * ppm).astype(int) + 3)
        union = np.zeros((size[1], size[0]), np.uint8)
        sum_area_pixels = 0
        for state in placed.values():
            polygon_px = np.rint((state["polygon"] - lo) * ppm).astype(np.int32)
            one = np.zeros_like(union)
            cv2.fillPoly(one, [polygon_px], 1)
            sum_area_pixels += int(np.count_nonzero(one))
            union |= one
        rectangle_mask = np.zeros_like(union)
        box_px = np.rint((box - lo) * ppm).astype(np.int32)
        cv2.fillConvexPoly(rectangle_mask, box_px, 1)
        union_area = max(1, int(np.count_nonzero(union)))
        rect_area = max(1, int(np.count_nonzero(rectangle_mask)))
        overlap_pixels = max(0, sum_area_pixels - union_area)
        gap_pixels = int(np.count_nonzero(
            (rectangle_mask != 0) & (union == 0)
        ))
        outside_pixels = int(np.count_nonzero(
            (rectangle_mask == 0) & (union != 0)
        ))
        fill_error = (gap_pixels + outside_pixels + overlap_pixels * 3) / \
            float(rect_area)
        if fill_error > config.MAX_RECTANGLE_FILL_ERROR:
            return None
        dimension_penalty = 0.0
        if width < config.TARGET_MIN_SHORT_MM - gap_margin:
            dimension_penalty += \
                config.TARGET_MIN_SHORT_MM - gap_margin - width
        if height < config.TARGET_MIN_LONG_MM - gap_margin:
            dimension_penalty += \
                config.TARGET_MIN_LONG_MM - gap_margin - height
        area_candidate_penalty = 0.0
        if self.rectangle_candidates:
            area_candidate_penalty = min(
                abs(height - long_side) + abs(width - short_side)
                for long_side, short_side in self.rectangle_candidates
            )
        score = (
            fill_error * 1000.0 +
            seam_error * 2.0 +
            dimension_penalty +
            area_candidate_penalty * 0.5
        )
        copied = {
            pid: {
                "angle": state["angle"],
                "translation": state["translation"].copy(),
                "polygon": state["polygon"].copy(),
            }
            for pid, state in placed.items()
        }
        return score, copied, rect

    def _normalize_to_target(self, placed, rectangle, divider_x_mm,
                             source_side="left", apply_final_gap=False):
        box = cv2.boxPoints(rectangle)
        edge01 = box[1] - box[0]
        edge12 = box[2] - box[1]
        long_vec = edge01 if np.linalg.norm(edge01) >= np.linalg.norm(edge12) \
            else edge12
        # The divider is vertical in rectified A4 coordinates. Rotate the
        # complete assembly as one rigid body so the rectangle's longest side
        # is vertical and therefore parallel to the divider.
        long_angle = math.degrees(math.atan2(
            float(long_vec[1]), float(long_vec[0])
        ))
        global_angle = 90.0 - long_angle
        global_r = rotation_matrix_deg(global_angle)

        rotated_polygons = {
            pid: state["polygon"].dot(global_r.T)
            for pid, state in placed.items()
        }
        final_offsets = {
            pid: np.zeros(2, np.float32) for pid in placed
        }
        if apply_final_gap and len(placed) > 1:
            # Solve and validate with the small geometric seam first. Only a
            # verified complete rectangle is opened for the physical target
            # layout. Moving opposite centroid groups by half the difference
            # changes a 0.8 mm seam into a 10 mm endpoint clearance.
            extra_gap = max(
                0.0,
                config.FINAL_PIECE_ENDPOINT_GAP_MM -
                config.PIECE_ASSEMBLY_GAP_MM
            )
            centroids = {
                pid: polygon_centroid(poly)
                for pid, poly in rotated_polygons.items()
            }
            for axis in (0, 1):
                ordered = sorted(
                    ((float(center[axis]), pid)
                     for pid, center in centroids.items()),
                    key=lambda item: item[0]
                )
                groups = []
                for coordinate, pid in ordered:
                    if not groups or abs(
                            coordinate - groups[-1][0]
                    ) > config.FINAL_GAP_CENTROID_GROUP_TOL_MM:
                        groups.append([coordinate, [pid]])
                    else:
                        groups[-1][1].append(pid)
                        count = len(groups[-1][1])
                        groups[-1][0] = (
                            groups[-1][0] * (count - 1) + coordinate
                        ) / count
                middle = (len(groups) - 1) * 0.5
                for group_index, (_, piece_ids) in enumerate(groups):
                    axis_offset = (group_index - middle) * extra_gap
                    for pid in piece_ids:
                        final_offsets[pid][axis] = axis_offset
            for pid in rotated_polygons:
                rotated_polygons[pid] = (
                    rotated_polygons[pid] + final_offsets[pid]
                )
        all_points = np.vstack(list(rotated_polygons.values()))
        lo = np.min(all_points, axis=0)
        hi = np.max(all_points, axis=0)
        size = hi - lo
        margin = config.TARGET_MARGIN_MM
        if source_side == "right":
            # Source pieces occupy the right region: centre the assembly in
            # the left region, leaving a margin on both sides.
            target_left = margin
            available_width = divider_x_mm - 2.0 * margin
        else:
            # Source pieces occupy the left region: place into the right.
            target_left = divider_x_mm + margin
            available_width = config.PAPER_W_MM - divider_x_mm - \
                2.0 * margin
        available_height = config.PAPER_H_MM - 2 * config.TARGET_MARGIN_MM
        if size[0] > available_width or size[1] > available_height:
            return None, None
        desired_lo = np.array([
            target_left + (available_width - size[0]) * 0.5,
            config.TARGET_MARGIN_MM + (available_height - size[1]) * 0.5,
        ], np.float32)
        shift = desired_lo - lo
        result = {}
        for pid, state in placed.items():
            angle = state["angle"] + global_angle
            polygon = rotated_polygons[pid] + shift
            translation = global_r.dot(state["translation"]) + shift + \
                final_offsets[pid]
            result[pid] = {
                "angle": angle,
                "translation": translation.astype(np.float32),
                "polygon": polygon.astype(np.float32),
            }
        return result, (float(size[0]), float(size[1]))
