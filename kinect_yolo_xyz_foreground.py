import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
import kinect


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"D:\final year project\inmoov_tool_detector\models\best.pt"

# Kinect v1 RGB camera intrinsics
FX = 525.0
FY = 525.0
CX = 319.5
CY = 239.5

# Valid Kinect depth range.
# These are ONLY used to reject invalid depth values.
# They are NOT background thresholds.
MIN_DEPTH_MM = 500
MAX_DEPTH_MM = 4500

# Depth histogram resolution
DEPTH_BIN_MM = 20

# Minimum number of pixels required for a valid depth cluster
MIN_CLUSTER_PIXELS = 8

# ------------------------------------------------------------
# Inner depth ROI size
#
# 1.00 = entire YOLO bounding box
# 0.70 = 70% of YOLO bounding box
# 0.60 = 60% of YOLO bounding box
# ------------------------------------------------------------
ROI_SCALE = 0.60


# YOLO classes
CLASS_NAMES = {
    0: "drill",
    1: "hammer",
    2: "pliers",
    3: "screwdriver",
    4: "wrench",
}


# ============================================================
# CREATE INNER DEPTH ROI
# ============================================================

def get_bbox_roi(
    x1,
    y1,
    x2,
    y2,
    width,
    height
):
    """
    Create a smaller central ROI inside the YOLO bounding box.

    This ROI is used for depth calculation.
    """

    w = x2 - x1
    h = y2 - y1

    margin_x = (
        1.0 - ROI_SCALE
    ) * 0.5 * w

    margin_y = (
        1.0 - ROI_SCALE
    ) * 0.5 * h

    rx1 = int(
        x1 + margin_x
    )

    ry1 = int(
        y1 + margin_y
    )

    rx2 = int(
        x2 - margin_x
    )

    ry2 = int(
        y2 - margin_y
    )

    # Keep ROI inside image
    rx1 = max(
        0,
        min(
            width - 1,
            rx1
        )
    )

    ry1 = max(
        0,
        min(
            height - 1,
            ry1
        )
    )

    rx2 = max(
        rx1 + 1,
        min(
            width,
            rx2
        )
    )

    ry2 = max(
        ry1 + 1,
        min(
            height,
            ry2
        )
    )

    return (
        rx1,
        ry1,
        rx2,
        ry2
    )


# ============================================================
# FOREGROUND DEPTH EXTRACTION
# ============================================================

def find_foreground_depth(
    depth_mm,
    x1,
    y1,
    x2,
    y2
):
    """
    Find the depth belonging to the detected tool.

    Process:

    YOLO bounding box
            ↓
    Smaller central ROI
            ↓
    Remove invalid depth
            ↓
    Depth histogram
            ↓
    Depth clusters
            ↓
    Select nearest strong cluster
            ↓
    Robust median depth
    """

    height, width = (
        depth_mm.shape[:2]
    )

    # --------------------------------------------------------
    # Get smaller inner ROI
    # --------------------------------------------------------

    rx1, ry1, rx2, ry2 = (
        get_bbox_roi(
            x1,
            y1,
            x2,
            y2,
            width,
            height
        )
    )

    roi = depth_mm[
        ry1:ry2,
        rx1:rx2
    ].astype(
        np.int32
    )

    # --------------------------------------------------------
    # Remove invalid depth
    # --------------------------------------------------------

    valid_mask = (
        (roi >= MIN_DEPTH_MM)
        &
        (roi <= MAX_DEPTH_MM)
    )

    valid = roi[
        valid_mask
    ]

    if valid.size < MIN_CLUSTER_PIXELS:
        return None

    # --------------------------------------------------------
    # Create depth histogram
    # --------------------------------------------------------

    dmin = int(
        valid.min()
    )

    dmax = int(
        valid.max()
    )

    start = (
        dmin
        // DEPTH_BIN_MM
    ) * DEPTH_BIN_MM

    end = (
        (
            dmax
            // DEPTH_BIN_MM
        )
        + 2
    ) * DEPTH_BIN_MM

    bins = np.arange(
        start,
        end + DEPTH_BIN_MM,
        DEPTH_BIN_MM
    )

    if len(bins) < 3:
        return None

    hist, edges = (
        np.histogram(
            valid,
            bins=bins
        )
    )

    occupied = (
        hist > 0
    )

    # --------------------------------------------------------
    # Find contiguous depth clusters
    # --------------------------------------------------------

    clusters = []

    i = 0

    while i < len(
        occupied
    ):

        if not occupied[i]:
            i += 1
            continue

        j = i

        while (
            j + 1 < len(occupied)
            and occupied[j + 1]
        ):
            j += 1

        count = int(
            hist[
                i:j + 1
            ].sum()
        )

        if (
            count
            >= MIN_CLUSTER_PIXELS
        ):

            clusters.append({
                "low": int(
                    edges[i]
                ),

                "high": int(
                    edges[j + 1]
                ),

                "count": count
            })

        i = j + 1

    if not clusters:
        return None

    # --------------------------------------------------------
    # Select nearest strong depth cluster
    # --------------------------------------------------------

    clusters.sort(
        key=lambda c:
        c["low"]
    )

    selected = (
        clusters[0]
    )

    # --------------------------------------------------------
    # Get pixels belonging to selected cluster
    # --------------------------------------------------------

    selected_mask = (
        valid_mask
        &
        (
            roi
            >= selected["low"]
        )
        &
        (
            roi
            < selected["high"]
        )
    )

    ys, xs = np.where(
        selected_mask
    )

    if (
        len(xs)
        < MIN_CLUSTER_PIXELS
    ):
        return None

    selected_depths = (
        roi[
            selected_mask
        ]
    )

    # Robust object depth
    object_depth_mm = float(
        np.median(
            selected_depths
        )
    )

    # Convert ROI coordinates
    # back to full image coordinates
    full_xs = (
        xs + rx1
    )

    full_ys = (
        ys + ry1
    )

    return {
        "depth_mm":
            object_depth_mm,

        "roi": (
            rx1,
            ry1,
            rx2,
            ry2
        ),

        "cluster_low":
            selected["low"],

        "cluster_high":
            selected["high"],

        "cluster_count":
            len(
                selected_depths
            ),

        "pixels_x":
            full_xs,

        "pixels_y":
            full_ys,
    }


# ============================================================
# DEPTH → XYZ
# ============================================================

def depth_to_xyz(
    depth_mm,
    u,
    v
):
    """
    Convert RGB pixel + Kinect depth
    to 3D coordinates in metres.

    Coordinate system:

    X = right
    Y = down
    Z = forward
    """

    Z = (
        depth_mm
        / 1000.0
    )

    X = (
        (u - CX)
        * Z
        / FX
    )

    Y = (
        (v - CY)
        * Z
        / FY
    )

    return X, Y, Z


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print(
        "InMoov Kinect + YOLO + REAL-TIME XYZ"
    )
    print("=" * 65)

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not os.path.exists(
        MODEL_PATH
    ):

        raise FileNotFoundError(
            "\nYOLO model not found:\n"
            + MODEL_PATH
        )

    print(
        "[INFO] YOLO model:"
    )

    print(
        MODEL_PATH
    )

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print(
        "\n[INFO] Loading YOLO model..."
    )

    model = YOLO(
        MODEL_PATH
    )

    print(
        "[INFO] YOLO model loaded."
    )

    # --------------------------------------------------------
    # Test Kinect
    # --------------------------------------------------------

    print(
        "\n[INFO] Starting Kinect..."
    )

    frame_rgb = (
        kinect.get_rgb()
    )

    if frame_rgb is None:

        raise RuntimeError(
            "Could not get RGB frame from Kinect."
        )

    depth_test = (
        kinect.get_depth_mm(
            registered=True
        )
    )

    if depth_test is None:

        raise RuntimeError(
            "Could not get registered depth."
        )

    print(
        "[INFO] Kinect RGB + registered depth OK."
    )

    print(
        "\n[INFO] System ready."
    )

    print(
        "[INFO] Move the tool in front of Kinect."
    )

    print(
        "[INFO] X, Y and Z should change in real time."
    )

    print(
        "[INFO] Inner ROI is used for depth calculation."
    )

    print(
        f"[INFO] Inner ROI scale = {ROI_SCALE:.2f}"
    )

    print(
        "[INFO] Press Q or ESC to exit.\n"
    )

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    fps_start = (
        time.perf_counter()
    )

    fps_counter = 0

    display_fps = 0.0

    try:

        while True:

            # =================================================
            # GET RGB
            # =================================================

            frame_rgb = (
                kinect.get_rgb()
            )

            if frame_rgb is None:
                continue

            # =================================================
            # RGB → BGR
            #
            # Kinect returns RGB.
            # OpenCV expects BGR.
            # =================================================

            frame = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )

            # =================================================
            # GET REGISTERED DEPTH
            # =================================================

            depth_mm = (
                kinect.get_depth_mm(
                    registered=True
                )
            )

            if depth_mm is None:
                continue

            # =================================================
            # IMAGE SIZE
            # =================================================

            height, width = (
                frame.shape[:2]
            )

            # Safety check
            if (
                depth_mm.shape[:2]
                !=
                (
                    height,
                    width
                )
            ):

                depth_mm = cv2.resize(
                    depth_mm,
                    (
                        width,
                        height
                    ),
                    interpolation=(
                        cv2.INTER_NEAREST
                    )
                )

            # =================================================
            # YOLO
            # =================================================

            results = (
                model.predict(
                    source=frame,
                    conf=0.50,
                    verbose=False
                )
            )

            annotated = (
                frame.copy()
            )

            # =================================================
            # PROCESS DETECTIONS
            # =================================================

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    confidence = float(
                        box.conf[0]
                    )

                    class_id = int(
                        box.cls[0]
                    )

                    name = (
                        CLASS_NAMES.get(
                            class_id,
                            str(class_id)
                        )
                    )

                    # ------------------------------------------------
                    # YOLO bounding box
                    # ------------------------------------------------

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[
                            0
                        ].tolist()
                    )

                    x1 = max(
                        0,
                        min(
                            width - 1,
                            x1
                        )
                    )

                    y1 = max(
                        0,
                        min(
                            height - 1,
                            y1
                        )
                    )

                    x2 = max(
                        0,
                        min(
                            width - 1,
                            x2
                        )
                    )

                    y2 = max(
                        0,
                        min(
                            height - 1,
                            y2
                        )
                    )

                    # ------------------------------------------------
                    # Find object depth
                    # ------------------------------------------------

                    depth_result = (
                        find_foreground_depth(
                            depth_mm,
                            x1,
                            y1,
                            x2,
                            y2
                        )
                    )

                    # ------------------------------------------------
                    # Draw YOLO bounding box
                    # ------------------------------------------------

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # ------------------------------------------------
                    # No valid depth
                    # ------------------------------------------------

                    if (
                        depth_result
                        is None
                    ):

                        cv2.putText(
                            annotated,
                            (
                                f"{name} "
                                f"{confidence:.2f}"
                                f" | No depth"
                            ),
                            (
                                x1,
                                max(
                                    25,
                                    y1 - 10
                                )
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 255),
                            2
                        )

                        continue

                    # =================================================
                    # OBJECT DEPTH
                    # =================================================

                    object_depth_mm = (
                        depth_result[
                            "depth_mm"
                        ]
                    )

                    # =================================================
                    # REPRESENTATIVE OBJECT PIXEL
                    # =================================================

                    u = int(
                        np.median(
                            depth_result[
                                "pixels_x"
                            ]
                        )
                    )

                    v = int(
                        np.median(
                            depth_result[
                                "pixels_y"
                            ]
                        )
                    )

                    # =================================================
                    # XYZ
                    # =================================================

                    X, Y, Z = (
                        depth_to_xyz(
                            object_depth_mm,
                            u,
                            v
                        )
                    )

                    # =================================================
                    # DRAW INNER DEPTH ROI
                    #
                    # KEEP THIS BOX.
                    # It shows the region used for depth.
                    # =================================================

                    rx1, ry1, rx2, ry2 = (
                        depth_result[
                            "roi"
                        ]
                    )

                    cv2.rectangle(
                        annotated,
                        (rx1, ry1),
                        (rx2, ry2),
                        (255, 255, 0),
                        1
                    )

                    # =================================================
                    # DRAW SELECTED XYZ POINT
                    # =================================================

                    cv2.circle(
                        annotated,
                        (u, v),
                        6,
                        (255, 0, 0),
                        -1
                    )

                    # =================================================
                    # TERMINAL OUTPUT
                    # =================================================

                    print(
                        f"\r"
                        f"{name:12s} "
                        f"Conf={confidence:.2f} | "
                        f"X={X:+.3f} m | "
                        f"Y={Y:+.3f} m | "
                        f"Z={Z:.3f} m | "
                        f"Depth={object_depth_mm:.0f} mm",
                        end="",
                        flush=True
                    )

                    # =================================================
                    # DISPLAY OBJECT NAME
                    # =================================================

                    cv2.putText(
                        annotated,
                        (
                            f"{name} "
                            f"{confidence:.2f}"
                        ),
                        (
                            x1,
                            max(
                                20,
                                y1 - 30
                            )
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2
                    )

                    # =================================================
                    # DISPLAY XYZ
                    # =================================================

                    cv2.putText(
                        annotated,
                        (
                            f"X:{X:+.3f} "
                            f"Y:{Y:+.3f} "
                            f"Z:{Z:.3f} m"
                        ),
                        (
                            x1,
                            min(
                                height - 10,
                                y2 + 22
                            )
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (255, 255, 0),
                        2
                    )

                    # =================================================
                    # DISPLAY DEPTH
                    # =================================================

                    cv2.putText(
                        annotated,
                        (
                            f"Depth:"
                            f"{object_depth_mm:.0f} mm"
                        ),
                        (
                            x1,
                            min(
                                height - 10,
                                y2 + 42
                            )
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (255, 255, 0),
                        2
                    )

            # =================================================
            # FPS
            # =================================================

            fps_counter += 1

            elapsed = (
                time.perf_counter()
                - fps_start
            )

            if elapsed >= 1.0:

                display_fps = (
                    fps_counter
                    / elapsed
                )

                fps_counter = 0

                fps_start = (
                    time.perf_counter()
                )

            cv2.putText(
                annotated,
                f"FPS: {display_fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            # =================================================
            # DISPLAY
            # =================================================

            cv2.imshow(
                "InMoov - Kinect + YOLO + XYZ",
                annotated
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if (
                key == ord("q")
                or key == 27
            ):

                break

    finally:

        print(
            "\n\n[INFO] Stopping Kinect..."
        )

        try:

            kinect.stop()

        except Exception as e:

            print(
                f"[WARNING] Kinect stop: {e}"
            )

        cv2.destroyAllWindows()

        print(
            "[INFO] Program finished."
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()