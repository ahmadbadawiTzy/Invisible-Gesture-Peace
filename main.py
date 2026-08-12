import argparse
import os
import time

import cv2

from src.camera import Camera
from src.gesture_detector import GestureDetector
from src.hand_tracker import HandTracker
from src.invisible_effect import InvisibleEffect

STATE_NORMAL = "NORMAL"
STATE_INVISIBLE = "INVISIBLE"

FADE_STEP = 0.08
WINDOW_NAME = "Invisible Gesture Peace"
STALL_SECONDS = 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Invisible Gesture Peace")
    parser.add_argument(
        "--debug-fps",
        action="store_true",
        help="Tampilkan overlay FPS real-time + deteksi freeze/stall di window.",
    )
    args = parser.parse_args()

    try:
        camera = Camera(device_index=0, width=1280, height=720)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return

    try:
        hand_tracker = HandTracker(model_path="models/hand_landmarker.task")
        invisible_effect = InvisibleEffect()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        camera.release()
        return

    gesture_detector = GestureDetector(required_consecutive_frames=3)

    state = STATE_NORMAL
    visibility = 0.0
    recapturing = False
    show_debug = os.environ.get("DEBUG_GESTURE") == "1"

    fps = 0.0
    frames = 0
    stalls = 0
    prev_time = time.monotonic()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    print("Tekan 'b' untuk re-capture background, 'q' untuk keluar.")
    if args.debug_fps:
        print("[debug] Mode diagnostic FPS aktif (overlay + deteksi stall).")
    print("Automatic background capture dimulai... jangan berada di depan kamera.")

    try:
        while True:
            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if frames == 0 else 0.9 * fps + 0.1 * instant_fps
                frames += 1
            if dt > STALL_SECONDS:
                stalls += 1
                print(
                    f"[debug] STALL: jeda antar frame {dt:.2f}s "
                    f"(frame di loop tidak terupdate?) - stall ke-{stalls}.",
                    flush=True,
                )

            frame = camera.read_frame()
            if frame is None:
                continue

            frame = cv2.flip(frame, 1)

            raw_peace = False
            landmarks = None
            if recapturing or invisible_effect.background is None:
                if invisible_effect.capture_background(frame):
                    recapturing = False
                    print("Background terkunci.")
            else:
                landmarks = hand_tracker.process_frame(frame)
                raw_peace = gesture_detector.detect_peace(landmarks)
                peace = gesture_detector.is_peace_gesture(landmarks)

                if peace:
                    if state == STATE_NORMAL:
                        state = STATE_INVISIBLE
                        print("State -> INVISIBLE")
                else:
                    if state == STATE_INVISIBLE:
                        state = STATE_NORMAL
                        print("State -> NORMAL")

            target_visibility = 1.0 if state == STATE_INVISIBLE else 0.0
            if visibility < target_visibility:
                visibility = min(target_visibility, visibility + FADE_STEP)
            elif visibility > target_visibility:
                visibility = max(target_visibility, visibility - FADE_STEP)

            output = invisible_effect.apply(frame, state, visibility, landmarks)

            hand_tracker.draw_landmarks(output, landmarks)

            if state == STATE_INVISIBLE:
                text_color = (255, 0, 255)
            else:
                text_color = (0, 255, 0)
            cv2.putText(
                output,
                state,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                4,
            )
            cv2.putText(
                output,
                state,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                text_color,
                2,
            )

            if raw_peace:
                cv2.putText(
                    output,
                    "Peace Detected",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            if recapturing or invisible_effect.background is None:
                cv2.putText(
                    output,
                    "Capturing background... stay out of frame",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 165, 255),
                    2,
                )

            if show_debug:
                self_is_peace, reason_lines = gesture_detector.explain(landmarks)
                panel_lines = []
                if landmarks is None:
                    panel_lines.append("hand: NOT detected")
                else:
                    score = hand_tracker.last_score
                    panel_lines.append(
                        f"hand confidence: {score:.3f}" if score is not None else "hand confidence: n/a"
                    )
                panel_lines.extend(reason_lines)

                panel_w, panel_h = 460, 34 + 22 * len(panel_lines)
                cv2.rectangle(
                    output, (10, 78), (10 + panel_w, 90 + panel_h), (0, 0, 0), -1
                )
                cv2.putText(
                    output,
                    panel_lines[0],
                    (20, 108),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )
                for i, line in enumerate(panel_lines[1:], start=1):
                    color = (120, 255, 120) if "YES" in line else (255, 200, 120)
                    cv2.putText(
                        output,
                        line,
                        (20, 108 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                    )
                cv2.putText(
                    output,
                    f"peace raw: {self_is_peace} | debounced({gesture_detector.count}/{gesture_detector.window}>=majority): {gesture_detector.debounced}",
                    (20, 110 + len(panel_lines) * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )

            if args.debug_fps:
                fps_text = f"FPS: {fps:5.1f} | stalls: {stalls}"
                sz = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.putText(
                    output,
                    fps_text,
                    (output.shape[1] - sz[0][0] - 20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_debug = not show_debug
                print(f"[debug] debug overlay: {'ON' if show_debug else 'OFF'}")
            if key == ord("b"):
                invisible_effect.start_background_capture()
                recapturing = True
                state = STATE_NORMAL
                visibility = 0.0
                gesture_detector.reset()
                print("Mulai re-capture background...")

        if args.debug_fps:
            print(f"[debug] Rata-rata FPS: {fps:.1f}, total frame: {frames}, stalls: {stalls}")

    except KeyboardInterrupt:
        print("Keluar.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()