"""Debug overlays for the camera and rectified paper views."""

import cv2
import numpy as np

import config


def _paper_mm_to_camera(points_mm, paper_result):
    points = np.asarray(points_mm, np.float32).reshape(-1, 2).copy()
    points[:, 0] *= config.WARP_PX_PER_MM
    points[:, 1] *= config.WARP_PX_PER_MM
    transformed = cv2.perspectiveTransform(
        points.reshape(-1, 1, 2), paper_result.paper_px_to_camera
    )
    return transformed.reshape(-1, 2)


def draw_original_view(frame_bgr, paper_result, divider_x, divider_found,
                       pieces, solution):
    """Keep the display in camera coordinates before and after A4 locking."""
    out = frame_bgr.copy()
    cv2.polylines(
        out, [paper_result.corners_camera.astype(np.int32)],
        True, config.COLOR_PAPER, config.DISPLAY_A4_EDGE_THICKNESS_PX
    )
    divider_mm = divider_x / config.WARP_PX_PER_MM
    divider_camera = _paper_mm_to_camera(
        [[divider_mm, 0.0], [divider_mm, config.PAPER_H_MM]], paper_result
    ).astype(np.int32)
    cv2.line(
        out, tuple(divider_camera[0]), tuple(divider_camera[1]),
        config.COLOR_DIVIDER if divider_found else (0, 128, 255), 2
    )

    if solution is not None:
        overlay = out.copy()
        for placement in solution.placements:
            target_camera = _paper_mm_to_camera(
                placement.polygon_mm, paper_result
            ).astype(np.int32)
            color = config.TARGET_COLORS[
                placement.piece_id % len(config.TARGET_COLORS)
            ]
            cv2.fillPoly(overlay, [target_camera], color)
        out = cv2.addWeighted(overlay, 0.30, out, 0.70, 0)

    target_by_id = {}
    if solution is not None:
        target_by_id = {p.piece_id: p for p in solution.placements}
    for piece in pieces:
        polygon_camera = _paper_mm_to_camera(
            piece.polygon_mm, paper_result
        ).astype(np.int32)
        grasp_camera = _paper_mm_to_camera(
            [piece.grasp_mm], paper_result
        )[0].astype(np.int32)
        cv2.polylines(out, [polygon_camera], True, config.COLOR_PIECE, 1)
        cv2.circle(out, tuple(grasp_camera), 5, config.COLOR_GRASP, -1)
        cv2.putText(
            out, "P{}".format(piece.piece_id),
            (int(grasp_camera[0]) + 6, int(grasp_camera[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_GRASP, 2
        )
        placement = target_by_id.get(piece.piece_id)
        if placement is not None:
            target_polygon = _paper_mm_to_camera(
                placement.polygon_mm, paper_result
            ).astype(np.int32)
            target_grasp = _paper_mm_to_camera(
                [placement.target_grasp_mm], paper_result
            )[0].astype(np.int32)
            color = config.TARGET_COLORS[
                piece.piece_id % len(config.TARGET_COLORS)
            ]
            cv2.polylines(
                out, [target_polygon], True, color,
                config.TARGET_PREVIEW_EDGE_THICKNESS
            )
            cv2.circle(out, tuple(target_grasp), 6, (255, 0, 255), 2)
            cv2.line(out, tuple(grasp_camera), tuple(target_grasp),
                     (255, 0, 255), 1)
            cv2.putText(
                out, "T{} A{:.1f}".format(
                    piece.piece_id, placement.rotation_deg
                ),
                tuple(np.mean(target_polygon, axis=0).astype(np.int32)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2
            )
    return out


def draw_detection(warped, divider_x, divider_found, pieces, mask=None):
    out = warped.copy()
    divider_color = config.COLOR_DIVIDER if divider_found else (0, 128, 255)
    cv2.line(out, (divider_x, 0), (divider_x, out.shape[0] - 1),
             divider_color, 2)
    for piece in pieces:
        polygon_px = np.rint(
            piece.polygon_mm * config.WARP_PX_PER_MM
        ).astype(np.int32)
        grasp_px = tuple(np.rint(
            piece.grasp_mm * config.WARP_PX_PER_MM
        ).astype(int))
        cv2.polylines(out, [polygon_px], True, config.COLOR_PIECE, 2)
        cv2.circle(out, grasp_px, 6, config.COLOR_GRASP, -1)
        cv2.putText(out, "P{}".format(piece.piece_id),
                    (grasp_px[0] + 7, grasp_px[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, config.COLOR_GRASP, 2)
    return out


def draw_solution(warped, solution):
    out = warped.copy()
    if solution is None:
        cv2.putText(out, "NO SOLUTION", (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return out
    for placement in solution.placements:
        color = config.TARGET_COLORS[
            placement.piece_id % len(config.TARGET_COLORS)
        ]
        polygon_px = np.rint(
            placement.polygon_mm * config.WARP_PX_PER_MM
        ).astype(np.int32)
        grasp_px = tuple(np.rint(
            placement.target_grasp_mm * config.WARP_PX_PER_MM
        ).astype(int))
        overlay = out.copy()
        cv2.fillPoly(overlay, [polygon_px], color)
        cv2.addWeighted(overlay, 0.28, out, 0.72, 0, out)
        cv2.polylines(
            out, [polygon_px], True, color,
            config.TARGET_PREVIEW_EDGE_THICKNESS
        )
        cv2.circle(out, grasp_px, 6, (0, 0, 255), -1)
        label = "P{} ({:.1f},{:.1f}) A{:.1f}".format(
            placement.piece_id,
            placement.target_grasp_mm[0],
            placement.target_grasp_mm[1],
            placement.rotation_deg,
        )
        cv2.putText(out, label, (grasp_px[0] + 6, grasp_px[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    text = "{} score:{:.1f} rect:{:.1f}x{:.1f} nodes:{}".format(
        "FULL" if solution.complete else
        "PARTIAL {}/{}".format(solution.placed_count, 4),
        solution.score, solution.rectangle_size_mm[0],
        solution.rectangle_size_mm[1], solution.search_nodes
    )
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (255, 255, 255), 1)
    return out
