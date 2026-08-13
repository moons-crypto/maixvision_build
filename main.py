"""MaixCAM vision, puzzle solving and STM32 UART entry point."""

# 1. Import modules.
import cv2
import numpy as np
from maix import app, camera, display, image, time, uart

import config
# 3. Visual processing functions (A4, divider and piece detection).
from divider_detector import detect_divider
from paper_detector import PaperLocker, find_a4, warp_paper
from piece_detector import (
    detect_pieces,
    estimate_source_side,
    PieceTemporalFilter,
)
# 4. Puzzle algorithm (enumeration plus backtracking rectangle solver).
from puzzle_solver import BacktrackingPuzzleSolver
from visualizer import draw_original_view


def _bottom_left_xy(point):
    """Convert to lower-left origin, with gantry X/Y axes exchanged.

    Internal paper coordinates: x right (0..297), y down (0..210).
    Output gantry coordinates: X up (0..210), Y right (0..297).
    """
    return config.PAPER_H_MM - float(point[1]), float(point[0])


def _bottom_left_angle(angle_deg):
    """Convert relative rotation to the swapped gantry coordinate basis.

    (Xout,Yout)=(-yin,xin) is a +90-degree basis rotation with determinant
    +1, so a relative rotation keeps its sign and magnitude.
    """
    angle = (float(angle_deg) + 180.0) % 360.0 - 180.0
    # Use (-180, 180] in command frames so the half-turn is printed as 180.
    return 180.0 if abs(angle + 180.0) < 1e-6 else angle


def _command_int(value):
    """Round a millimetre/degree command value to a plain signed integer."""
    return int(round(float(value)))


# 5. UART helpers. Coordinates are A4-paper millimetres.
def init_uart():
    if not config.UART_ENABLE:
        print("UART,DISABLED")
        return None
    try:
        serial_dev = uart.UART(config.UART_DEVICE, config.UART_BAUD)
        print("UART,READY,device={},baud={}".format(
            config.UART_DEVICE, config.UART_BAUD
        ))
        return serial_dev
    except Exception as error:
        # Vision remains usable even if STM32 is unplugged.
        print("UART,INIT_ERROR,{}".format(error))
        return None


def uart_send(serial_dev, message):
    frame = str(message).rstrip("\r\n") + config.UART_LINE_END
    if serial_dev is None:
        print("UART,SKIP,{}".format(frame.strip()))
        return False
    try:
        serial_dev.write_str(frame)
        print("UART,TX,{}".format(frame.strip()))
        time.sleep_ms(config.UART_SEND_INTERVAL_MS)
        return True
    except Exception as error:
        print("UART,TX_ERROR,{}".format(error))
        return False


def send_solution_uart(serial_dev, solution, source_pieces):
    """Send four complete MOVE poses once, after rectangle verification."""
    if solution is None or not solution.complete or \
            len(solution.placements) != 4:
        print("UART,NOT_SENT,solution_incomplete")
        return False
    source_by_id = {piece.piece_id: piece for piece in source_pieces}
    # STM32 Serial_ParseSolutionHeader expects the count immediately after
    # "SOLUTION," (for example "SOLUTION,4").
    frames = ["SOLUTION,4"]
    for placement in sorted(
            solution.placements, key=lambda item: item.piece_id):
        source = source_by_id.get(placement.piece_id)
        if source is None:
            print("UART,NOT_SENT,missing_piece={}".format(
                placement.piece_id
            ))
            return False
        source_x, source_y = _bottom_left_xy(source.grasp_mm)
        target_x, target_y = _bottom_left_xy(
            placement.target_grasp_mm
        )
        output_angle = _bottom_left_angle(placement.rotation_deg)
        frames.append(
            "MOVE,{},{},{},{},{},{}".format(
                placement.piece_id,
                _command_int(source_x), _command_int(source_y),
                _command_int(target_x), _command_int(target_y),
                _command_int(output_angle)
            )
        )
    frames.append("SOLUTION,END")
    sent_all = True
    for frame in frames:
        if not uart_send(serial_dev, frame):
            sent_all = False
            break
    print("UART,RESULT,{}".format("OK" if sent_all else "FAILED"))
    return sent_all


def print_solution(solution, source_pieces=None):
    if solution is None:
        print("SOLUTION,NONE")
        return
    print("SOLUTION,{}".format(len(solution.placements)))
    source_by_id = {
        piece.piece_id: piece for piece in (source_pieces or [])
    }
    for p in solution.placements:
        source_piece = source_by_id.get(p.piece_id)
        target_x, target_y = _bottom_left_xy(p.target_grasp_mm)
        output_angle = _bottom_left_angle(p.rotation_deg)
        if source_piece is None:
            print("MOVE,{},UNKNOWN,UNKNOWN,{},{},{}".format(
                p.piece_id, _command_int(target_x),
                _command_int(target_y), _command_int(output_angle)
            ))
            continue
        source_x, source_y = _bottom_left_xy(source_piece.grasp_mm)
        print("MOVE,{},{},{},{},{},{}".format(
            p.piece_id,
            _command_int(source_x), _command_int(source_y),
            _command_int(target_x), _command_int(target_y),
            _command_int(output_angle)
        ))
    print("SOLUTION,END")


def main():
    # 2. Initialize camera, screen and UART.
    cam = camera.Camera(config.CAM_W, config.CAM_H,
                        image.Format.FMT_BGR888)
    screen = display.Display()
    serial_dev = init_uart()
    cam.skip_frames(30)
    locker = PaperLocker()
    solver = BacktrackingPuzzleSolver()
    piece_filter = PieceTemporalFilter()
    solution = None
    stable_frames = 0
    previous_centers = None
    frozen = False
    solving = False
    solve_attempt = 0
    best_partial = None
    uart_sent = False
    frozen_frame = None
    frozen_pieces = None
    frozen_divider_x = None
    frozen_divider_found = False
    frozen_confidence = 0.0
    frozen_source_side = "left"
    divider_samples = []
    locked_divider_x = None
    locked_divider_confidence = 0.0
    vision_frame_index = 0
    cached_divider_x = config.WARP_W // 2
    cached_divider_found = False
    cached_confidence = 0.0
    cached_raw_pieces = []
    cached_pieces = []
    vision_has_result = False
    paper_snapshot = None
    source_side = None
    last_print_ms = time.time_ms()

    # 6. Main loop: A4/divider/piece vision followed by puzzle search.
    while not app.need_exit():
        if paper_snapshot is None:
            frame = cam.read()
            if frame is None:
                time.sleep_ms(2)
                continue
            bgr = image.image2cv(frame, ensure_bgr=False, copy=False)
        else:
            bgr = paper_snapshot

        if frozen:
            view = draw_original_view(
                frozen_frame, locker.result, frozen_divider_x,
                frozen_divider_found, frozen_pieces, solution
            )
            solve_state = "FULL" if solution is not None and \
                solution.complete else "PARTIAL"
            status = "FROZEN P:4 SOLVE:{}".format(solve_state)
            cv2.rectangle(view, (0, 0), (config.CAM_W, 29), (0, 0, 0), -1)
            cv2.putText(view, status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            screen.show(image.cv2image(view, bgr=True, copy=False))
            time.sleep_ms(5)
            continue

        if solving:
            solve_started_ms = time.time_ms()
            try:
                candidate_solution = solver.solve(
                    frozen_pieces,
                    frozen_divider_x / config.WARP_PX_PER_MM,
                    search_variant=solve_attempt,
                    source_side=frozen_source_side
                )
            except TypeError as error:
                if "source_side" not in str(error):
                    raise
                # Compatibility with an older puzzle_solver.py left on the
                # device. It always places into the right region, so this is
                # geometrically correct only when the source is on the left.
                print("SOLVER_COMPAT,old_api,source={}".format(
                    frozen_source_side
                ))
                candidate_solution = solver.solve(
                    frozen_pieces,
                    frozen_divider_x / config.WARP_PX_PER_MM,
                    search_variant=solve_attempt
                )
            if candidate_solution is not None:
                solve_elapsed_ms = time.time_ms() - solve_started_ms
                print("TRIAL,{},{},placed={},score={:.2f},nodes={},"
                      "skip={},ms={}".format(
                    solve_attempt,
                    "FULL" if candidate_solution.complete else "PARTIAL",
                    candidate_solution.placed_count,
                    candidate_solution.score,
                    candidate_solution.search_nodes,
                    solver.cache_hits, solve_elapsed_ms
                ))
                if candidate_solution.complete and \
                        candidate_solution.placed_count == 4:
                    solution = candidate_solution
                    print_solution(solution, frozen_pieces)
                    # 7. Send poses only after all four pieces form a rectangle.
                    if not uart_sent:
                        uart_sent = send_solution_uart(
                            serial_dev, solution, frozen_pieces
                        )
                    frozen = True
                    solving = False
                    continue
                if best_partial is None or \
                        (-candidate_solution.placed_count,
                         candidate_solution.score) < \
                        (-best_partial.placed_count, best_partial.score):
                    best_partial = candidate_solution
                # Show this trial, not only the historical best one.  Different
                # search variants can therefore be seen changing in the target
                # area while the best partial result is still kept separately.
                solution = candidate_solution
            elif best_partial is not None:
                # A trial may exhaust its branch without returning a layout.
                # Keep a useful preview on screen in that case.
                solution = best_partial
            solve_attempt += 1
            if solve_attempt >= config.PUZZLE_SOLVE_TRIALS:
                print("SOLVER,EXHAUSTED,trials={},best_placed={}".format(
                    solve_attempt,
                    0 if best_partial is None else best_partial.placed_count
                ))
                if best_partial is not None:
                    solution = best_partial
                print_solution(solution, frozen_pieces)
                frozen = True
                solving = False
                continue
            view = draw_original_view(
                frozen_frame, locker.result, frozen_divider_x,
                frozen_divider_found, frozen_pieces, solution
            )
            status = "SOLVING TRY:{} NOW:{}/4 BEST:{}/4 GAP:{:.1f}".format(
                solve_attempt,
                0 if solution is None else solution.placed_count,
                0 if best_partial is None else best_partial.placed_count,
                config.PIECE_ASSEMBLY_GAP_MM
            )
            cv2.rectangle(view, (0, 0), (config.CAM_W, 29), (0, 0, 0), -1)
            cv2.putText(view, status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            screen.show(image.cv2image(view, bgr=True, copy=False))
            time.sleep_ms(5)
            continue

        if not locker.locked:
            corners, _, _, candidate = find_a4(bgr)
            locker.update(corners)
            if locker.locked and paper_snapshot is None:
                # From this point onward all vision and solving use exactly
                # this frame. Camera motion or later frames cannot change the
                # detected pieces while the algorithm is running.
                paper_snapshot = bgr.copy()
                print("A4,SNAPSHOT,LOCKED")
            preview = bgr.copy()
            if corners is not None:
                cv2.polylines(preview, [corners.astype("int32")],
                              True, config.COLOR_PAPER,
                              config.DISPLAY_A4_EDGE_THICKNESS_PX)
            source = candidate[2] if candidate is not None else "NONE"
            cv2.putText(preview, "A4:{} LOCK:{}/{}".format(
                source, len(locker.samples), config.PAPER_LOCK_FRAMES),
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                config.COLOR_PAPER, 2)
            screen.show(image.cv2image(preview, bgr=True, copy=False))
            continue

        # A4 has been confirmed: freeze the photographed scene before divider,
        # piece detection and puzzle solving.
        if paper_snapshot is None:
            paper_snapshot = bgr.copy()
            print("A4,SNAPSHOT,LOCKED")
        bgr = paper_snapshot

        vision_frame_index += 1
        # The A4 image is a frozen snapshot. Re-running the same expensive
        # segmentation cannot reveal new information and only makes the LCD
        # appear stuck.
        run_vision = not vision_has_result
        if run_vision:
            vision_started_ms = time.time_ms()
            warped = warp_paper(bgr, locker.result)
            if locked_divider_x is None:
                divider_x, divider_found, confidence, _ = \
                    detect_divider(warped)
                if divider_found:
                    if divider_samples and abs(
                            divider_x - divider_samples[-1]) > \
                            config.DIVIDER_LOCK_MAX_JUMP_PX:
                        divider_samples = []
                    divider_samples.append(divider_x)
                    divider_samples = divider_samples[
                        -config.DIVIDER_LOCK_FRAMES:
                    ]
                    if len(divider_samples) >= \
                            config.DIVIDER_LOCK_FRAMES:
                        locked_divider_x = int(round(float(
                            np.median(divider_samples)
                        )))
                        locked_divider_confidence = confidence
                        print("DIVIDER,LOCKED,x={},samples={}".format(
                            locked_divider_x, divider_samples
                        ))
            else:
                divider_x = locked_divider_x
                divider_found = True
                confidence = locked_divider_confidence
            if source_side is None and divider_found:
                estimated_side, left_score, right_score = \
                    estimate_source_side(warped, divider_x)
                raw_pieces, piece_mask = detect_pieces(
                    warped, divider_x, estimated_side
                )
                fallback_used = False
                other_count = -1
                if len(raw_pieces) != 4:
                    other_side = "left" if estimated_side == "right" \
                        else "right"
                    other_pieces, other_mask = detect_pieces(
                        warped, divider_x, other_side
                    )
                    other_count = len(other_pieces)
                    # Keep the side closest to the required four pieces; area
                    # estimation only decides which side is attempted first.
                    if (abs(len(other_pieces) - 4), -len(other_pieces)) < \
                            (abs(len(raw_pieces) - 4), -len(raw_pieces)):
                        estimated_side = other_side
                        raw_pieces, piece_mask = other_pieces, other_mask
                    fallback_used = True
                source_side = estimated_side
                print("REGION,source={},target={},pieces={},fallback={},"
                      "other={},quick_scores=({}, {})".format(
                          source_side,
                          "left" if source_side == "right" else "right",
                          len(raw_pieces), int(fallback_used), other_count,
                          left_score, right_score
                      ))
            else:
                active_side = source_side or "left"
                raw_pieces, piece_mask = detect_pieces(
                    warped, divider_x, active_side
                )
            pieces = piece_filter.update(raw_pieces)
            cached_divider_x = divider_x
            cached_divider_found = divider_found
            cached_confidence = confidence
            cached_raw_pieces = raw_pieces
            cached_pieces = pieces
            vision_has_result = True
            print("VISION_TIME,ms={}".format(
                time.time_ms() - vision_started_ms
            ))
        else:
            divider_x = cached_divider_x
            divider_found = cached_divider_found
            confidence = cached_confidence
            raw_pieces = cached_raw_pieces
            pieces = cached_pieces

        if run_vision:
            current_centers = {
                piece.piece_id: piece.source_center_mm.copy()
                for piece in pieces
            }
            if len(pieces) == 4 and previous_centers is not None and \
                    set(current_centers) == set(previous_centers):
                movement = max(
                    float(np.linalg.norm(
                        current_centers[piece_id] -
                        previous_centers[piece_id]
                    ))
                    for piece_id in current_centers
                )
                if movement <= config.FOUR_PIECE_STABLE_MOVE_MM:
                    stable_frames += 1
                else:
                    stable_frames = 0
            else:
                stable_frames = 0
            previous_centers = current_centers

        if divider_found and len(pieces) == 4 and \
                stable_frames >= config.FOUR_PIECE_FREEZE_FRAMES:
            frozen_frame = bgr.copy()
            frozen_pieces = list(pieces)
            frozen_divider_x = divider_x
            frozen_divider_found = divider_found
            frozen_confidence = confidence
            frozen_source_side = source_side or "left"
            solving = True
            solve_attempt = 0
            best_partial = None
            uart_sent = False
            solution = None

        view = draw_original_view(
            bgr, locker.result, divider_x, divider_found, pieces, solution
        )
        status = "LOCK LINE:{} {:.2f} P:{} SRC:{} SOLVE:{}".format(
            "OK" if divider_found else "MID", confidence, len(pieces),
            (source_side or "?").upper()[0],
            ("FULL" if solution.complete else "PART") if
            solution is not None else "WAIT"
        )
        cv2.rectangle(view, (0, 0), (config.CAM_W, 29), (0, 0, 0), -1)
        cv2.putText(view, status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (255, 255, 255), 1)
        screen.show(image.cv2image(view, bgr=True, copy=False))

        now_ms = time.time_ms()
        if run_vision or now_ms - last_print_ms >= 1500:
            solve_state = "WAIT"
            if solution is not None:
                solve_state = "FULL" if solution.complete else "PARTIAL"
            print("VISION,line={},conf={:.2f},raw={},tracked={},stable={},"
                  "solve={}".format(
                      "OK" if divider_found else "MID",
                      confidence, len(raw_pieces), len(pieces),
                      stable_frames, solve_state
                  ))
            if run_vision:
                for piece in pieces:
                    print("PIECE,id={},center=({:.2f},{:.2f}),"
                          "grasp=({:.2f},{:.2f}),vertices={}".format(
                              piece.piece_id,
                              piece.source_center_mm[0],
                              piece.source_center_mm[1],
                              piece.grasp_mm[0], piece.grasp_mm[1],
                              len(piece.polygon_mm)
                          ))
            last_print_ms = now_ms


if __name__ == "__main__":
    main()
