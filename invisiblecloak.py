import cv2
import numpy as np
import time

def main():
    cap = cv2.VideoCapture(0)          # 0 = default webcam
    if not cap.isOpened():
        print("Couldn't open webcam. Close Zoom/Teams or check Privacy settings.")
        return

    time.sleep(2)                      # warm up camera

    # --- Capture background (step out of frame for a moment) ---
    background = None
    for _ in range(60):
        ok, frame = cap.read()
        if not ok:
            print("Frame not captured from camera.")
            return
        frame = np.flip(frame, axis=1)           # mirror like a selfie
        if background is None:
            background = frame.astype("float")
        else:
            cv2.accumulateWeighted(frame, background, 0.1)
    background = cv2.convertScaleAbs(background)
    print("Background captured. Step into frame with a RED cloth.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = np.flip(frame, axis=1)

        # BGR -> HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red is at both ends of hue; use two ranges
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = mask1 + mask2

        # Clean up mask
        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        red_mask = cv2.dilate(red_mask, kernel, iterations=1)
        inv_mask = cv2.bitwise_not(red_mask)

        current_part = cv2.bitwise_and(frame, frame, mask=inv_mask)
        background_part = cv2.bitwise_and(background, background, mask=red_mask)
        output = cv2.addWeighted(current_part, 1, background_part, 1, 0)

        cv2.imshow("Invisibility Cloak - press q to quit", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
