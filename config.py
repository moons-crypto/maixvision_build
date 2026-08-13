"""MaixCAM puzzle vision configuration.

All geometric values use millimetres after the A4 perspective transform.
"""

CAM_W = 640
CAM_H = 480
# Refresh the LCD every camera frame, but run the expensive perspective warp
# and three-path piece segmentation only on every Nth frame.
VISION_PROCESS_EVERY_N_FRAMES = 2

# STM32 UART. MaixCAM UART0 uses /dev/ttyS0 at 115200 baud in the existing
# competition wiring. Set UART_ENABLE=False when running without STM32.
UART_ENABLE = True
UART_DEVICE = "/dev/ttyS0"
UART_BAUD = 115200
UART_LINE_END = "\r\n"
UART_SEND_INTERVAL_MS = 8
# MOVE frames use the A4 lower-left corner as (0,0), with axes exchanged to
# match the gantry installation: X points up, Y points right.
OUTPUT_COORDINATE_ORIGIN = "BOTTOM_LEFT_XY_SWAPPED"

# Landscape A4: source pieces on the left, target area on the right.
PAPER_W_MM = 297.0
PAPER_H_MM = 210.0
WARP_PX_PER_MM = 2.0
WARP_W = int(PAPER_W_MM * WARP_PX_PER_MM)
WARP_H = int(PAPER_H_MM * WARP_PX_PER_MM)

# A4 detection.
PAPER_MIN_AREA_RATIO = 0.08
PAPER_MAX_AREA_RATIO = 0.95
PAPER_ASPECT_TOL = 0.38
PAPER_LOCK_FRAMES = 3
PAPER_MAX_CORNER_JUMP_PX = 12.0
PAPER_DARK_MAX_V = 155
PAPER_DARK_MAX_S = 210
TABLE_SAMPLE_SIZE = 24
TABLE_COLOR_MIN_DIFF = 12
PAPER_CONSENSUS_DISTANCE_PX = 22.0
PAPER_CONSENSUS_BONUS = 0.65
PAPER_OPPOSITE_EDGE_RATIO_MIN = 0.60
PAPER_OPPOSITE_EDGE_RATIO_MAX = 1.70
PAPER_DETECT_MODE = "otsu_first"
# Fixed field colours: black background, orange A4, black divider, white
# pieces. OpenCV HSV hue uses 0..179; orange normally lies around 5..30.
PAPER_ORANGE_H_MIN = 3
PAPER_ORANGE_H_MAX = 35
PAPER_ORANGE_S_MIN = 80
PAPER_ORANGE_V_MIN = 45
PAPER_ORANGE_COMPONENT_MIN_AREA_RATIO = 0.025
PAPER_ORANGE_TOTAL_MIN_AREA_RATIO = 0.16
PAPER_ORANGE_LINE_FIT_DISTANCE_PX = 10.0
PAPER_ORANGE_CORNER_MAX_REFINEMENT_PX = 20.0
PAPER_ORANGE_MAX_COMPONENTS = 4
PAPER_ORANGE_CENTER_PENALTY = 0.35

# Vertical divider detection.
DIVIDER_SEARCH_HALF_MM = 25.0
DIVIDER_MIN_WIDTH_RATIO = 0.55
DIVIDER_MAX_THICKNESS_MM = 5.5
DIVIDER_LOCK_FRAMES = 1
DIVIDER_LOCK_MAX_JUMP_PX = 4
DIVIDER_ROW_STEP = 3

# White pieces on an orange/coloured, matte A4 sheet.
PIECE_MIN_AREA_MM2 = 60.0
PIECE_MAX_AREA_MM2 = 12000.0
PIECE_MIN_SOLIDITY = 0.30
PIECE_MIN_VERTICES = 3
# Detection accepts a noisier polygon first; near-collinear vertices are
# simplified afterwards. Rejecting >5 before simplification caused misses.
PIECE_MAX_VERTICES = 7
PIECE_SOLVER_PREFERRED_MAX_VERTICES = 5
PIECE_BORDER_MARGIN_MM = 3.0
PIECE_WHITE_MIN_V = 135
PIECE_WHITE_MAX_S = 110
PIECE_CANNY_LOW = 20
PIECE_CANNY_HIGH = 75
PIECE_EDGE_CLOSE_PX = 3
COLLINEAR_VERTEX_MIN_ANGLE_DEG = 170.0
PAPER_FOREGROUND_LAB_MIN_DISTANCE = 14.0
PIECE_TRACK_MATCH_MM = 18.0
PIECE_TRACK_CONFIRM_FRAMES = 1
PIECE_TRACK_KEEP_MISSES = 5
PIECE_TRACK_HISTORY = 5
# Balanced electromagnetic grasp score inside each piece:
# score = edge_weight * normalized distance-to-edge
#       + center_weight * normalized closeness-to-area-centroid.
GRASP_EDGE_CLEARANCE_WEIGHT = 0.75
GRASP_CENTROID_CLOSENESS_WEIGHT = 0.25

# Solver.
EDGE_LENGTH_TOL_MM = 12.0
OVERLAP_TOL_MM2 = 15.0
MIN_SHARED_EDGE_MM = 10.0
MIN_EDGE_OVERLAP_RATIO = 0.30
MAX_SEARCH_NODES = 15000
# Candidate ordering already puts the most likely rectangle first. A layout is
# accepted only after four-piece, overlap and rectangle validation, so stop at
# the first verified complete result.
MAX_SOLUTIONS = 1
SOLVER_RASTER_PX_PER_MM = 2.0
MAX_RECTANGLE_FILL_ERROR = 0.19
PIECE_ASSEMBLY_GAP_MM = 0.8
# Applied only after a complete rectangle has been solved. It changes final
# display/UART target poses without weakening the rectangle search.
FINAL_PIECE_ENDPOINT_GAP_MM = 5.0
# Centroids closer than this on one axis are treated as the same row/column
# while opening the verified assembly.
FINAL_GAP_CENTROID_GROUP_TOL_MM = 5.0
TARGET_GAP_DIMENSION_MARGIN_MM = 2.0 * PIECE_ASSEMBLY_GAP_MM
TARGET_PREVIEW_EDGE_THICKNESS = 1
# The scene is already a frozen A4 snapshot, so no repeated-frame stability
# confirmation is needed before starting the solver.
FOUR_PIECE_FREEZE_FRAMES = 0
FOUR_PIECE_STABLE_MOVE_MM = 2.0
PUZZLE_SOLVE_TRIALS = 12
SOLVER_INITIAL_NODE_LIMIT = 12000
SOLVER_MAX_NODE_LIMIT = 30000
SOLVER_NODE_GROWTH = 2500
SOLVER_MAX_EDGE_TOL_MM = 22.0
RECTANGLE_EDGE_LOCK_TOL_MM = 2.0
RECTANGLE_CANDIDATE_LIMIT = 12
PARTIAL_OUTLINE_WEIGHT = 1.5
FIVE_VERTEX_ANGLE_WEIGHT = 4.0
FIVE_VERTEX_360_TOL_DEG = 12.0
CONCAVE_ANGLE_MIN_EXCESS_DEG = 3.0
JUNCTION_VERTEX_MATCH_MM = 3.0
# Successful geometry templates survive a program restart on MaixCAM.
PUZZLE_MEMORY_PATH = "/mnt/data/puzzle_memory.json"
PUZZLE_MEMORY_MAX_TEMPLATES = 20
PUZZLE_MEMORY_SHAPE_RMS_MM = 3.0

# Target rectangle required by the problem.
TARGET_MIN_SHORT_MM = 50.0
TARGET_MAX_SHORT_MM = 90.0
TARGET_MIN_LONG_MM = 90.0
TARGET_MAX_LONG_MM = 120.0
TARGET_MARGIN_MM = 8.0

# Display colours are BGR.
COLOR_PAPER = (0, 255, 255)
DISPLAY_A4_EDGE_THICKNESS_PX = 1
COLOR_DIVIDER = (0, 255, 0)
COLOR_PIECE = (255, 80, 0)
COLOR_GRASP = (0, 0, 255)
TARGET_COLORS = [
    (255, 80, 80),
    (80, 255, 80),
    (80, 160, 255),
    (255, 80, 255),
]
