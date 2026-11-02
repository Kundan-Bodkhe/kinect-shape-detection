import cv2
import numpy as np
import time
from ultralytics import YOLO
import kinect


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"D:\final year project\shape detection model\shape_detection\models\best.pt"

CONF_THRESHOLD = 0.50

# Kinect v1 intrinsics
FX = 525.0
FY = 525.0
CX = 319.5
CY = 239.5

# Valid Kinect depth range
MIN_DEPTH_MM = 500
MAX_DEPTH_MM = 4500

# Inner ROI used for depth analysis
ROI_SCALE = 0.60

# Depth histogram resolution
DEPTH_BIN_MM = 15

# Maximum gap between depth bins before creating a new cluster
MAX_CLUSTER_GAP_MM = 30

# Minimum number of pixels for a depth candidate
MIN_CLUSTER_PIXELS = 5


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "drill",
    1: "hammer",
    2: "pliers",
    3: "screwdriver",
    4: "wrench"
}


# ============================================================
# DEPTH CLUSTERING
# ============================================================

def get_depth_cluster(depth_roi):
    """
    Find the most likely object depth inside a bounding box.

    The algorithm:
    1. Removes invalid depth values.
    2. Creates a depth histogram.
    3. Groups nearby depth bins into clusters.
    4. Gives preference to clusters with:
       - enough pixels
       - good spatial concentration
       - proximity to the center of the ROI
    5. Returns median depth and representative pixel.
    """

    h, w = depth_roi.shape

    valid_mask = (
        (depth_roi >= MIN_DEPTH_MM) &
        (depth_roi <= MAX_DEPTH_MM)
    )

    ys, xs = np.where(valid_mask)

    if len(xs) < MIN_CLUSTER_PIXELS:
        return None

    depths = depth_roi[valid_mask].astype(np.float32)

    # --------------------------------------------------------
    # Depth histogram
    # --------------------------------------------------------

    min_depth = int(depths.min())
    max_depth = int(depths.max())

    bins = np.arange(
        min_depth,
        max_depth + DEPTH_BIN_MM,
        DEPTH_BIN_MM
    )

    if len(bins) < 2:
        return None

    hist, edges = np.histogram(depths, bins=bins)

    occupied = np.where(hist > 0)[0]

    if len(occupied) == 0:
        return None

    # --------------------------------------------------------
    # Group nearby depth bins
    # --------------------------------------------------------

    clusters = []

    start_bin = occupied[0]
    previous_bin = occupied[0]

    for current_bin in occupied[1:]:

        gap = (
            edges[current_bin]
            - edges[previous_bin + 1]
        )

        if gap <= MAX_CLUSTER_GAP_MM:

            previous_bin = current_bin

        else:

            low = edges[start_bin]
            high = edges[previous_bin + 1]

            mask = (
                (depths >= low) &
                (depths <= high)
            )

            count = int(np.sum(mask))

            if count >= MIN_CLUSTER_PIXELS:
                clusters.append({
                    "low": low,
                    "high": high,
                    "count": count
                })

            start_bin = current_bin
            previous_bin = current_bin

    # Add final cluster
    low = edges[start_bin]
    high = edges[previous_bin + 1]

    mask = (
        (depths >= low) &
        (depths <= high)
    )

    count = int(np.sum(mask))

    if count >= MIN_CLUSTER_PIXELS:

        clusters.append({
            "low": low,
            "high": high,
            "count": count
        })

    if not clusters:
        return None

    # --------------------------------------------------------
    # Score each depth cluster spatially
    # --------------------------------------------------------

    center_x = (w - 1) / 2.0
    center_y = (h - 1) / 2.0

    max_distance = np.sqrt(
        center_x ** 2 +
        center_y ** 2
    )

    best_cluster = None
    best_score = -1

    for cluster in clusters:

        low = cluster["low"]
        high = cluster["high"]

        pixel_mask = (
            (depth_roi >= low) &
            (depth_roi <= high) &
            valid_mask
        )

        cy_pixels, cx_pixels = np.where(pixel_mask)

        if len(cx_pixels) < MIN_CLUSTER_PIXELS:
            continue

        # Distance of cluster pixels from bbox center
        distances = np.sqrt(
            (cx_pixels - center_x) ** 2 +
            (cy_pixels - center_y) ** 2
        )

        normalized_distance = np.mean(
            distances
        ) / max_distance

        # 1 = close to center
        centrality = 1.0 - normalized_distance

        centrality = np.clip(
            centrality,
            0.0,
            1.0
        )

        # Pixel support
        pixel_support = np.sqrt(
            cluster["count"]
        )

        # Stronger weight toward center
        score = (
            pixel_support *
            (0.3 + 0.7 * centrality)
        )

        if score > best_score:

            best_score = score

            best_cluster = {
                "low": low,
                "high": high,
                "count": cluster["count"],
                "mask": pixel_mask
            }

    if best_cluster is None:
        return None

    # --------------------------------------------------------
    # Get median depth
    # --------------------------------------------------------

    selected_mask = best_cluster["mask"]

    selected_depths = depth_roi[selected_mask]

    if len(selected_depths) == 0:
        return None

    median_depth = float(
        np.median(selected_depths)
    )

    # --------------------------------------------------------
    # Representative pixel
    # --------------------------------------------------------

    selected_y, selected_x = np.where(
        selected_mask
    )

    representative_x = int(
        np.median(selected_x)
    )

    representative_y = int(
        np.median(selected_y)
    )

    return {
        "depth_mm": median_depth,
        "x": representative_x,
        "y": representative_y,
        "pixels": best_cluster["count"]
    }


# ============================================================
# XYZ CALCULATION
# ============================================================

def depth_to_xyz(u, v, depth_mm):

    z = depth_mm / 1000.0

    x = (
        (u - CX) *
        z /
        FX
    )

    y = (
        (v - CY) *
        z /
        FY
    )

    return x, y, z


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading YOLO model...")

    model = YOLO(MODEL_PATH)

    print("YOLO model loaded.")
    print("Starting Kinect + YOLO tracking...")
    print()
    print("Press 'q' to quit.")

    previous_time = time.time()

    try:

        while True:

            # ==================================================
            # GET KINECT RGB
            # ==================================================

            frame_rgb = kinect.get_rgb()

            # Kinect gives RGB
            # OpenCV expects BGR
            frame = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )

            # ==================================================
            # GET REGISTERED DEPTH
            # ==================================================

            depth_mm = kinect.get_depth_mm(
                registered=True
            )

            # ==================================================
            # YOLO + BYTE TRACK
            # ==================================================

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONF_THRESHOLD,
                verbose=False
            )

            if not results:
                continue

            result = results[0]

            # ==================================================
            # PROCESS ALL DETECTIONS
            # ==================================================

            if result.boxes is not None:

                boxes = result.boxes

                # Bounding boxes
                xyxy = boxes.xyxy.cpu().numpy()

                # Confidence
                confidences = boxes.conf.cpu().numpy()

                # Classes
                classes = boxes.cls.cpu().numpy()

                # Tracking IDs
                if boxes.id is not None:

                    track_ids = (
                        boxes.id
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                else:

                    track_ids = [
                        -1
                    ] * len(xyxy)

                # ==============================================
                # PROCESS EACH OBJECT
                # ==============================================

                for box, confidence, cls, track_id in zip(
                    xyxy,
                    confidences,
                    classes,
                    track_ids
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        box
                    )

                    # Keep coordinates inside image
                    x1 = max(
                        0,
                        min(
                            x1,
                            frame.shape[1] - 1
                        )
                    )

                    x2 = max(
                        0,
                        min(
                            x2,
                            frame.shape[1] - 1
                        )
                    )

                    y1 = max(
                        0,
                        min(
                            y1,
                            frame.shape[0] - 1
                        )
                    )

                    y2 = max(
                        0,
                        min(
                            y2,
                            frame.shape[0] - 1
                        )
                    )

                    if x2 <= x1 or y2 <= y1:
                        continue

                    # ==========================================
                    # OBJECT NAME
                    # ==========================================

                    class_id = int(cls)

                    object_name = CLASS_NAMES.get(
                        class_id,
                        f"class_{class_id}"
                    )

                    # ==========================================
                    # DRAW YOLO BOUNDING BOX
                    # ==========================================

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # ==========================================
                    # INNER DEPTH ROI
                    # ==========================================

                    box_width = x2 - x1
                    box_height = y2 - y1

                    roi_width = int(
                        box_width * ROI_SCALE
                    )

                    roi_height = int(
                        box_height * ROI_SCALE
                    )

                    roi_x1 = (
                        x1 +
                        (box_width - roi_width) // 2
                    )

                    roi_y1 = (
                        y1 +
                        (box_height - roi_height) // 2
                    )

                    roi_x2 = roi_x1 + roi_width
                    roi_y2 = roi_y1 + roi_height

                    # Make sure ROI is valid
                    if (
                        roi_x2 <= roi_x1 or
                        roi_y2 <= roi_y1
                    ):
                        continue

                    # ==========================================
                    # DRAW DEPTH ROI
                    # ==========================================

                    cv2.rectangle(
                        frame,
                        (roi_x1, roi_y1),
                        (roi_x2, roi_y2),
                        (255, 255, 0),
                        1
                    )

                    # ==========================================
                    # EXTRACT DEPTH ROI
                    # ==========================================

                    depth_roi = depth_mm[
                        roi_y1:roi_y2,
                        roi_x1:roi_x2
                    ]

                    # ==========================================
                    # FIND OBJECT DEPTH
                    # ==========================================

                    depth_result = get_depth_cluster(
                        depth_roi
                    )

                    if depth_result is None:

                        label = (
                            f"ID {track_id} "
                            f"{object_name} "
                            f"{confidence:.2f} "
                            f"| Depth: N/A"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 255),
                            2
                        )

                        continue

                    # ==========================================
                    # DEPTH PIXEL
                    # ==========================================

                    local_x = depth_result["x"]
                    local_y = depth_result["y"]

                    depth_value = (
                        depth_result["depth_mm"]
                    )

                    # Convert ROI coordinates
                    # back to full RGB coordinates
                    u = roi_x1 + local_x
                    v = roi_y1 + local_y

                    # ==========================================
                    # CALCULATE XYZ
                    # ==========================================

                    X, Y, Z = depth_to_xyz(
                        u,
                        v,
                        depth_value
                    )

                    # ==========================================
                    # DRAW XYZ POINT
                    # ==========================================

                    cv2.circle(
                        frame,
                        (u, v),
                        5,
                        (255, 0, 0),
                        -1
                    )

                    # ==========================================
                    # OBJECT LABEL
                    # ==========================================

                    label = (
                        f"ID {track_id} "
                        f"{object_name} "
                        f"{confidence:.2f}"
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2
                    )

                    # ==========================================
                    # XYZ TEXT
                    # ==========================================

                    xyz_text = (
                        f"X:{X:+.2f} "
                        f"Y:{Y:+.2f} "
                        f"Z:{Z:.2f} m"
                    )

                    cv2.putText(
                        frame,
                        xyz_text,
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2
                    )

                    # ==========================================
                    # DEPTH TEXT
                    # ==========================================

                    depth_text = (
                        f"D:{depth_value:.0f} mm"
                    )

                    cv2.putText(
                        frame,
                        depth_text,
                        (x1, y2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2
                    )

                    # ==========================================
                    # TERMINAL OUTPUT
                    # ==========================================

                    print(
                        f"ID {track_id} | "
                        f"{object_name} | "
                        f"Conf={confidence:.2f} | "
                        f"X={X:+.3f} m | "
                        f"Y={Y:+.3f} m | "
                        f"Z={Z:.3f} m | "
                        f"Depth={depth_value:.0f} mm"
                    )

            # ==================================================
            # FPS
            # ==================================================

            current_time = time.time()

            fps = 1.0 / (
                current_time -
                previous_time
            )

            previous_time = current_time

            fps_text = f"FPS: {fps:.1f}"

            cv2.putText(
                frame,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # ==================================================
            # SHOW FRAME
            # ==================================================

            cv2.imshow(
                "Kinect + YOLO + XYZ Tracking",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

    finally:

        print()
        print("Stopping Kinect...")

        kinect.stop()

        cv2.destroyAllWindows()

        print("Program stopped.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()