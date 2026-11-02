import cv2
import numpy as np
import kinect
from ultralytics import YOLO


# ============================================================
# YOLO MODEL
# ============================================================

MODEL_PATH = r"D:\final year project\inmoov_tool_detector\models\best.pt"

model = YOLO(MODEL_PATH)


# ============================================================
# YOUR YOLO CLASSES
# ============================================================

CLASS_NAMES = {
    0: "drill",
    1: "hammer",
    2: "pliers",
    3: "screwdriver",
    4: "wrench"
}


# ============================================================
# KINECT V1 INTRINSICS
# ============================================================

FX = 525.0
FY = 525.0

CX = 319.5
CY = 239.5


# ============================================================
# GET ROBUST DEPTH FROM OBJECT
# ============================================================

def get_object_depth(depth_mm, u, v):

    # Small 3x3 region around bounding-box center
    x1 = max(0, u - 1)
    x2 = min(depth_mm.shape[1], u + 2)

    y1 = max(0, v - 1)
    y2 = min(depth_mm.shape[0], v + 2)

    roi = depth_mm[y1:y2, x1:x2]

    # Valid Kinect depth
    valid = roi[
        (roi > 300) &
        (roi < 5000)
    ]

    if len(valid) == 0:
        return None

    # Median of only the tiny center region
    depth_mm_value = np.median(valid)

    print(
        f"Center=({u},{v}) | "
        f"Center depth={depth_mm_value:.0f} mm"
    )

    return depth_mm_value / 1000.0

# ============================================================
# DEPTH + PIXEL → XYZ
# ============================================================

def depth_to_xyz(u, v, depth_m):

    Z = depth_m

    X = (u - CX) * Z / FX

    Y = (v - CY) * Z / FY

    return X, Y, Z


# ============================================================
# MAIN
# ============================================================

def main():

    print("==========================================")
    print(" Kinect + YOLO + XYZ")
    print("==========================================")
    print("Model:")
    print(MODEL_PATH)
    print()
    print("Press Q to quit.")
    print()

    try:

        while True:

            # =================================================
            # GET KINECT RGB
            # =================================================

            rgb = kinect.get_rgb()

            frame = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )


            # =================================================
            # GET REGISTERED DEPTH
            # =================================================

            depth_mm = kinect.get_depth_mm(
                registered=True
            )


            # =================================================
            # YOLO DETECTION
            # =================================================

            results = model(
                frame,
                conf=0.50,
                verbose=False
            )


            # =================================================
            # PROCESS DETECTIONS
            # =================================================

            for result in results:

                for box in result.boxes:

                    # -----------------------------------------
                    # Bounding box
                    # -----------------------------------------

                    x1, y1, x2, y2 = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                    )

                    x1 = int(x1)
                    y1 = int(y1)
                    x2 = int(x2)
                    y2 = int(y2)


                    # -----------------------------------------
                    # Confidence
                    # -----------------------------------------

                    confidence = float(
                        box.conf[0]
                        .cpu()
                        .numpy()
                    )


                    # -----------------------------------------
                    # Class ID
                    # -----------------------------------------

                    class_id = int(
                        box.cls[0]
                        .cpu()
                        .numpy()
                    )


                    object_name = CLASS_NAMES.get(
                        class_id,
                        f"class_{class_id}"
                    )


                    # =================================================
                    # BOUNDING BOX CENTER
                    # =================================================

                    u = int(
                        (x1 + x2) / 2
                    )

                    v = int(
                        (y1 + y2) / 2
                    )


                    # =================================================
                    # GET OBJECT DEPTH
                    # =================================================

                    depth_m = get_object_depth(
                        depth_mm,
                        u,
                        v
                        
                        
                    )


                    # =================================================
                    # CALCULATE XYZ
                    # =================================================

                    if depth_m is not None:

                        X, Y, Z = depth_to_xyz(
                            u,
                            v,
                            depth_m
                        )

                        # Print to terminal
                        print(
                            f"{object_name:12s} | "
                            f"Conf: {confidence:.2f} | "
                            f"X: {X:+.3f} m | "
                            f"Y: {Y:+.3f} m | "
                            f"Z: {Z:.3f} m"
                        )

                        xyz_text = (
                            f"X:{X:+.3f} "
                            f"Y:{Y:+.3f} "
                            f"Z:{Z:.3f} m"
                        )

                    else:

                        xyz_text = "Depth unavailable"


                    # =================================================
                    # DRAW BOUNDING BOX
                    # =================================================

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )


                    # =================================================
                    # DRAW CENTER POINT
                    # =================================================

                    cv2.circle(
                        frame,
                        (u, v),
                        5,
                        (0, 0, 255),
                        -1
                    )


                    # =================================================
                    # OBJECT LABEL
                    # =================================================

                    label = (
                        f"{object_name} "
                        f"{confidence:.2f}"
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 30, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )


                    # =================================================
                    # XYZ LABEL
                    # =================================================

                    cv2.putText(
                        frame,
                        xyz_text,
                        (x1, max(y1 - 8, 40)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2
                    )


            # =================================================
            # SHOW IMAGE
            # =================================================

            cv2.imshow(
                "Kinect + YOLO + XYZ",
                frame
            )


            # =================================================
            # QUIT
            # =================================================

            if cv2.waitKey(1) & 0xFF == ord("q"):

                break


    finally:

        kinect.stop()

        cv2.destroyAllWindows()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()