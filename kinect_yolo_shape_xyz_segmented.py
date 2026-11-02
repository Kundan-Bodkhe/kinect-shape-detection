"""
Kinect v1 + YOLO shape detection + depth/XYZ reporting.

Expected model classes: circle, triangle, square, pentagon.
Terminal commands while running: circle, triangle, square, pentagon, all, help, quit.
Keyboard shortcuts in the video window: c, t, s, p, a, q.

Requires the existing kinect-senses `kinect` module to provide:
    kinect.get_rgb()
    kinect.get_depth_mm(registered=True)
    kinect.stop()

The registered depth image must align with the RGB image. FX/FY/CX/CY are
approximate Kinect v1 intrinsics and should be calibrated for accurate XYZ.
"""

from pathlib import Path
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO
import kinect


# ----------------------------- CONFIGURATION -------------------------------
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
CONF_THRESHOLD = 0.50
IMGSZ = 640

# Approximate Kinect v1 intrinsics. Calibrate for accurate XYZ coordinates.
FX = 525.0
FY = 525.0
CX = 319.5
CY = 239.5

MIN_DEPTH_MM = 500
MAX_DEPTH_MM = 4500
ROI_SCALE = 0.60
MIN_VALID_DEPTH_PIXELS = 8

CLASS_NAMES = {
    0: "circle",
    1: "triangle",
    2: "square",
    3: "pentagon",
}

VALID_COMMANDS = {"circle", "triangle", "square", "pentagon", "all"}
selected_shape = "all"
selection_lock = threading.Lock()
stop_requested = threading.Event()


def set_selected_shape(shape_name: str) -> None:
    """Change which shape's depth is printed."""
    global selected_shape
    shape_name = shape_name.strip().lower()

    if shape_name in VALID_COMMANDS:
        with selection_lock:
            selected_shape = shape_name
        if shape_name == "all":
            print("\n[COMMAND] Depth output selected: ALL shapes.")
        else:
            print(f"\n[COMMAND] Depth output selected: {shape_name}.")
    elif shape_name in {"quit", "exit"}:
        stop_requested.set()
        print("\n[COMMAND] Shutdown requested.")
    elif shape_name in {"help", "?"}:
        print("\nCommands: circle, triangle, square, pentagon, all, help, quit\n")
    else:
        print(f"\nUnknown command: {shape_name!r}. Type 'help' for commands.")


def terminal_command_listener() -> None:
    """Listen for terminal commands in a background thread."""
    print(
        "\nYou can type commands in this terminal while detection is running:\n"
        "  circle / triangle / square / pentagon -> report that shape's depth\n"
        "  all -> report all detected shapes\n"
        "  help -> show commands\n"
        "  quit -> stop the program\n"
    )
    while not stop_requested.is_set():
        try:
            command = input("shape> ")
        except (EOFError, KeyboardInterrupt):
            return
        set_selected_shape(command)


def get_depth_for_detection(depth_image: np.ndarray, box):
    """
    Estimate median depth inside the central part of a detection box.

    Returns depth in mm and a representative full-image pixel, or None when
    too few valid depth pixels exist.
    """
    if depth_image is None or depth_image.ndim != 2:
        return None

    image_h, image_w = depth_image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(x1, image_w - 1))
    x2 = max(0, min(x2, image_w))
    y1 = max(0, min(y1, image_h - 1))
    y2 = max(0, min(y2, image_h))

    if x2 <= x1 or y2 <= y1:
        return None

    box_w, box_h = x2 - x1, y2 - y1
    roi_w = max(1, int(box_w * ROI_SCALE))
    roi_h = max(1, int(box_h * ROI_SCALE))
    rx1 = x1 + (box_w - roi_w) // 2
    ry1 = y1 + (box_h - roi_h) // 2
    rx2, ry2 = min(x2, rx1 + roi_w), min(y2, ry1 + roi_h)

    roi = depth_image[ry1:ry2, rx1:rx2]
    valid_mask = (
        np.isfinite(roi)
        & (roi >= MIN_DEPTH_MM)
        & (roi <= MAX_DEPTH_MM)
    )
    ys, xs = np.where(valid_mask)

    if len(xs) < MIN_VALID_DEPTH_PIXELS:
        return None

    valid_depths = roi[valid_mask].astype(np.float32)
    median_depth = float(np.median(valid_depths))

    # Pick a valid pixel close to median depth and close to ROI centre.
    median_mask = valid_mask & (
        np.abs(roi.astype(np.float32) - median_depth) <= 30.0
    )
    my, mx = np.where(median_mask)
    if len(mx) == 0:
        my, mx = ys, xs

    centre_x = (roi.shape[1] - 1) / 2.0
    centre_y = (roi.shape[0] - 1) / 2.0
    best_i = int(np.argmin((mx - centre_x) ** 2 + (my - centre_y) ** 2))

    return {
        "depth_mm": median_depth,
        "u": int(rx1 + mx[best_i]),
        "v": int(ry1 + my[best_i]),
        "valid_pixels": int(len(valid_depths)),
        "roi": (rx1, ry1, rx2, ry2),
    }


def depth_to_xyz(u: int, v: int, depth_mm: float):
    """Convert pixel + Z depth into approximate camera-frame coordinates (m)."""
    z = float(depth_mm) / 1000.0
    x = ((float(u) - CX) * z) / FX
    y = ((float(v) - CY) * z) / FY
    return x, y, z


def classify_horizontal_position(center_x: float, frame_width: int):
    """
    Classify a bounding-box centre x into LEFT/RIGHT and a numbered zone.

    The single centre line is at frame_width / 2. Each side is split into four
    equal-width zones; 1 is closest to the centre line, 4 is closest to the edge.
    LEFT: centre strictly left of the line. RIGHT: on or right of the line.
    Returns (side, zone), e.g. ("LEFT", "L2") or ("RIGHT", "R4").
    """
    mid = frame_width / 2.0
    zone_width = mid / 4.0
    if center_x < mid:
        n = max(1, min(4 - int(center_x // zone_width), 4))
        return "LEFT", f"L{n}"
    n = min(int((center_x - mid) // zone_width) + 1, 4)
    return "RIGHT", f"R{n}"


def draw_position_zones(frame: np.ndarray) -> None:
    """Draw the centre partition, the zone boundary lines and L4..L1 | R1..R4 labels."""
    h, w = frame.shape[:2]
    step = w / 8.0
    centre_x = int(round(4 * step))
    for i in range(1, 8):
        x = int(round(i * step))
        if x == centre_x:
            continue
        cv2.line(frame, (x, 0), (x, h - 1), (160, 160, 160), 1)
    # Centre partition drawn last: thicker and a different colour.
    cv2.line(frame, (centre_x, 0), (centre_x, h - 1), (0, 255, 255), 2)
    zone_labels = ["L4", "L3", "L2", "L1", "R1", "R2", "R3", "R4"]
    for i, text in enumerate(zone_labels):
        label_x = int(round((i + 0.5) * step)) - 10
        # Dark outline first so the label stays readable on bright and dark scenes.
        cv2.putText(
            frame, text, (label_x, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3
        )
        cv2.putText(
            frame, text, (label_x, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Copy your new shape-detection best.pt beside this script, or "
            "edit MODEL_PATH at the top of this file."
        )

    print(f"Loading YOLO model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    print("Model loaded.")
    print(f"Model classes: {model.names}")

    loaded_names = {
        str(name).strip().lower()
        for name in (
            model.names.values()
            if isinstance(model.names, dict)
            else model.names
        )
    }
    expected_names = set(CLASS_NAMES.values())
    if not expected_names.issubset(loaded_names):
        print("\nWARNING: Model class names do not match all expected shapes.")
        print(f"Expected: {sorted(expected_names)}")
        print(f"Loaded:   {sorted(loaded_names)}")
        print("Verify that MODEL_PATH points to the new shape model.\n")

    threading.Thread(target=terminal_command_listener, daemon=True).start()

    print("\nStarting Kinect + YOLO shape detection. Press q in the video window to quit.")
    previous_time = time.time()

    try:
        while not stop_requested.is_set():
            frame_rgb = kinect.get_rgb()
            if frame_rgb is None:
                print("Warning: Kinect returned no RGB frame.")
                time.sleep(0.05)
                continue

            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            depth_mm = kinect.get_depth_mm(registered=True)
            if depth_mm is None:
                print("Warning: Kinect returned no registered depth frame.")
                continue

            # Predict is sufficient for per-frame shape detection. Tracking is
            # not needed to query a selected class and avoids tracker dependency.
            results = model.predict(
                source=frame,
                conf=CONF_THRESHOLD,
                imgsz=IMGSZ,
                verbose=False,
            )

            draw_position_zones(frame)

            detections = []
            if results:
                result = results[0]
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confidences = boxes.conf.cpu().numpy()
                    class_ids = boxes.cls.cpu().numpy().astype(int)

                    for box, confidence, class_id in zip(
                        xyxy, confidences, class_ids
                    ):
                        x1, y1, x2, y2 = [int(round(v)) for v in box]
                        h, w = frame.shape[:2]
                        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
                        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
                        if x2 <= x1 or y2 <= y1:
                            continue

                        # Prefer the names stored in the model itself.
                        try:
                            if isinstance(model.names, dict):
                                shape_name = str(model.names[class_id]).lower()
                            else:
                                shape_name = str(model.names[class_id]).lower()
                        except (KeyError, IndexError, TypeError):
                            shape_name = CLASS_NAMES.get(class_id, f"class_{class_id}")

                        side, zone = classify_horizontal_position(
                            (float(box[0]) + float(box[2])) / 2.0, w
                        )

                        depth_result = get_depth_for_detection(depth_mm, box)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame, f"{shape_name} {float(confidence):.2f} {zone}",
                            (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.58, (0, 255, 0), 2
                        )

                        if depth_result is None:
                            cv2.putText(
                                frame, "Depth: N/A",
                                (x1, min(h - 8, y2 + 22)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2
                            )
                            detections.append({
                                "shape": shape_name,
                                "confidence": float(confidence),
                                "depth_mm": None,
                                "side": side,
                                "zone": zone,
                            })
                            continue

                        depth_value = depth_result["depth_mm"]
                        u, v = depth_result["u"], depth_result["v"]
                        X, Y, Z = depth_to_xyz(u, v, depth_value)
                        rx1, ry1, rx2, ry2 = depth_result["roi"]

                        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1)
                        cv2.circle(frame, (u, v), 4, (255, 0, 0), -1)
                        cv2.putText(
                            frame, f"Depth Z: {depth_value:.0f} mm ({Z:.2f} m)",
                            (x1, min(h - 28, y2 + 22)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2
                        )
                        cv2.putText(
                            frame, f"X:{X:+.2f} Y:{Y:+.2f} Z:{Z:.2f} m",
                            (x1, min(h - 8, y2 + 42)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1
                        )

                        detections.append({
                            "shape": shape_name,
                            "confidence": float(confidence),
                            "depth_mm": float(depth_value),
                            "X": X, "Y": Y, "Z": Z,
                            "u": u, "v": v,
                            "side": side,
                            "zone": zone,
                        })

            with selection_lock:
                selection = selected_shape

            # Camera window always displays all detections. Terminal output
            # is filtered according to the command typed by the user.
            for detection in detections:
                if selection != "all" and detection["shape"] != selection:
                    continue

                if detection["depth_mm"] is None:
                    print(
                        f"[DEPTH] {detection['shape']} | "
                        f"conf={detection['confidence']:.2f} | "
                        f"Side: {detection['side']} | "
                        f"Position: {detection['zone']} | "
                        "Depth unavailable (not enough valid depth pixels)"
                    )
                else:
                    print(
                        f"[DEPTH] {detection['shape']} | "
                        f"conf={detection['confidence']:.2f} | "
                        f"Side: {detection['side']} | "
                        f"Position: {detection['zone']} | "
                        f"Depth={detection['depth_mm']:.0f} mm | "
                        f"X={detection['X']:+.3f} m, "
                        f"Y={detection['Y']:+.3f} m, "
                        f"Z={detection['Z']:.3f} m | "
                        f"pixel=({detection['u']},{detection['v']})"
                    )

            now = time.time()
            elapsed = now - previous_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            previous_time = now

            cv2.putText(
                frame, f"FPS: {fps:.1f}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
            cv2.putText(
                frame, f"Depth output: {selection}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2
            )
            cv2.imshow("Kinect + YOLO Shape Detection + Depth", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                stop_requested.set()
                break
            if key == ord("a"):
                set_selected_shape("all")
            elif key == ord("c"):
                set_selected_shape("circle")
            elif key == ord("t"):
                set_selected_shape("triangle")
            elif key == ord("s"):
                set_selected_shape("square")
            elif key == ord("p"):
                set_selected_shape("pentagon")

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received.")
    finally:
        stop_requested.set()
        print("\nStopping Kinect...")
        try:
            kinect.stop()
        except Exception as exc:
            print(f"Warning while stopping Kinect: {exc}")
        cv2.destroyAllWindows()
        print("Program stopped.")


if __name__ == "__main__":
    main()
