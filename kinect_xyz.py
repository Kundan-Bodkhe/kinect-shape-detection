import cv2
import numpy as np
import kinect


# ============================================================
# Kinect v1 RGB camera intrinsic parameters
# ============================================================

FX = 525.0
FY = 525.0

CX = 319.5
CY = 239.5


# ============================================================
# Convert pixel + depth to 3D XYZ
# ============================================================

def depth_to_xyz(u, v, depth_mm):

    # Convert millimetres to metres
    Z = depth_mm / 1000.0

    # Pinhole camera model
    X = (u - CX) * Z / FX
    Y = (v - CY) * Z / FY

    return X, Y, Z


# ============================================================
# Mouse callback
# ============================================================

def mouse_callback(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        depth_mm = param[y, x]

        # Check whether depth is valid
        if depth_mm <= 0:

            print("No valid depth at this pixel.")

            return

        X, Y, Z = depth_to_xyz(
            x,
            y,
            depth_mm
        )

        print()
        print("===================================")
        print(f"Pixel      : ({x}, {y})")
        print(f"Depth      : {depth_mm:.0f} mm")
        print(f"X          : {X:+.3f} m")
        print(f"Y          : {Y:+.3f} m")
        print(f"Z          : {Z:.3f} m")
        print("===================================")


# ============================================================
# Main
# ============================================================

def main():

    print("Starting Kinect XYZ test...")
    print()
    print("Click anywhere on the RGB image.")
    print("The terminal will show X, Y, Z.")
    print("Press Q to quit.")

    cv2.namedWindow("Kinect RGB")

    try:

        while True:

            # ------------------------------------------------
            # Get RGB image
            # ------------------------------------------------

            rgb = kinect.get_rgb()

            frame = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )


            # ------------------------------------------------
            # Get depth aligned with RGB
            # ------------------------------------------------

            depth_mm = kinect.get_depth_mm(
                registered=True
            )


            # ------------------------------------------------
            # Mouse callback uses current depth frame
            # ------------------------------------------------

            cv2.setMouseCallback(
                "Kinect RGB",
                mouse_callback,
                depth_mm
            )


            # ------------------------------------------------
            # Display RGB
            # ------------------------------------------------

            cv2.imshow(
                "Kinect RGB",
                frame
            )


            # ------------------------------------------------
            # Quit
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

    finally:

        kinect.stop()

        cv2.destroyAllWindows()


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()