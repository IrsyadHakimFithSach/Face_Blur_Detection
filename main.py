"""Peace Sign Blur Camera - entry point."""
import cv2
from hand_detector import HandDetector
from blur_controller import BlurController

GREEN, WHITE, YELLOW = (0, 255, 0), (255, 255, 255), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(frame, blur_pct, hands_count, peace_detected):
    cv2.putText(frame, f"Blur: {blur_pct}%", (10, 30), FONT, 0.8,
                GREEN if blur_pct > 0 else WHITE, 2)
    cv2.putText(frame, f"Tangan: {hands_count}/2", (10, 60), FONT, 0.8, WHITE, 2)
    if peace_detected:
        cv2.putText(frame, "Peace!", (10, 90), FONT, 0.8, YELLOW, 2)
    cv2.putText(frame, "L: toggle landmark | Q: keluar",
                (10, frame.shape[0] - 15), FONT, 0.5, WHITE, 1)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit("Tidak bisa membuka kamera (index 0).")

    detector = HandDetector()
    blur = BlurController(0.5, 0.5, 51)
    show_landmarks = True

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue  # ponytail: skip dropped frame, don't crash (AC5)
            frame = cv2.flip(frame, 1)  # mirror = more natural
            peace, annotated, count = detector.detect(frame, draw=show_landmarks)
            blur.update(peace)
            out = blur.apply(annotated)
            draw_hud(out, blur.blur_percentage, count, peace)
            cv2.imshow("Peace Blur Cam", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('l'):
                show_landmarks = not show_landmarks
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
