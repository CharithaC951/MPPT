import cv2
import mediapipe as mp
import numpy as np
import time

# ------------- CONFIG -------------

PROCESS_WIDTH       = 640      # resize width for MediaPipe speed
SHOULDER_MULTIPLIER = 2.6      # clear band ~ 2–3× shoulder width
MODEL_COMPLEXITY    = 0        # 0 fastest
BLUR_DOWNSCALE      = 0.5      # blur at half-res then upsample (speed)
BLUR_STRENGTH       = 35       # Gaussian kernel (odd, 25–61 good)
STRONG_BLUR_PASSES  = 3        # apply blur multiple times (soft background)
DRAW_DEBUG_RECT     = True
SHOW_WINDOW         = True     # (kept but not used)
ESC_KEY             = 27
RUN_POSE_AFTER_LOCK = False    # set True if you still want to run Pose after lock
# ----------------------------------

mp_pose = mp.solutions.pose

def _gaussian_stack_blur(img, k, passes):
    out = img
    for _ in range(max(1, passes)):
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out

def process_video_hhi(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("❌ Could not open input video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=MODEL_COMPLEXITY,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Lock state
    locked = False
    lock_x1, lock_x2 = None, None

    t0 = time.time()
    frames = 0
    print("▶️ Processing…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if not locked:
            # -------- Pose detection on downscaled frame (only until lock) --------
            scale = PROCESS_WIDTH / W if W > PROCESS_WIDTH else 1.0
            resized = cv2.resize(frame, (int(W * scale), int(H * scale)))
            rw, rh = resized.shape[1], resized.shape[0]

            results = pose.process(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

            pose_ok = False
            cx_det, bw_det = rw // 2, int(rw * 0.3)

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                lsh, rsh = lm[11], lm[12]
                vis_ok = (lsh.visibility > 0.5) and (rsh.visibility > 0.5)
                if vis_ok:
                    lx, rx = lsh.x * rw, rsh.x * rw
                    shoulder_width = abs(rx - lx)
                    if shoulder_width > 5:  # sane guard
                        cx_det = int((lx + rx) / 2)
                        bw_det = int(shoulder_width * SHOULDER_MULTIPLIER)
                        pose_ok = True

            if pose_ok:
                inv = 1.0 / scale
                cx_det = int(cx_det * inv)
                bw_det = int(bw_det * inv)

                x1 = max(0, cx_det - bw_det // 2)
                x2 = min(W, cx_det + bw_det // 2)

                # 🔒 LOCK HERE — from now on we never change x1/x2
                lock_x1, lock_x2 = x1, x2
                locked = True

                # If you want a minimum width in case of narrow shoulders, enforce here:
                # MIN_BAND_FRACTION = 0.25
                # min_w = int(W * MIN_BAND_FRACTION)
                # if (lock_x2 - lock_x1) < min_w:
                #     cx = (lock_x1 + lock_x2) // 2
                #     lock_x1 = max(0, cx - min_w // 2)
                #     lock_x2 = min(W, cx + min_w // 2)

        # If locked (or not yet locked with no detection), choose band
        if locked:
            x1, x2 = lock_x1, lock_x2
        else:
            # Not locked yet: use a centered default band so output is stable before first detection
            default_w = int(W * 0.35)
            x1 = (W // 2) - default_w // 2
            x2 = (W // 2) + default_w // 2

        # -------- Strong blur background & composite --------
        small = cv2.resize(frame, (int(W * BLUR_DOWNSCALE), int(H * BLUR_DOWNSCALE)))
        k = BLUR_STRENGTH | 1  # ensure odd
        blurred_small = _gaussian_stack_blur(small, k, STRONG_BLUR_PASSES)
        blurred = cv2.resize(blurred_small, (W, H))
        output = blurred.copy()
        output[:, x1:x2] = frame[:, x1:x2]

        if DRAW_DEBUG_RECT:
            cv2.rectangle(output, (x1, 0), (x2, H), (0, 255, 0), 2)
            if locked:
                cv2.putText(output, "LOCKED", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 220, 40), 2, cv2.LINE_AA)

        writer.write(output)

        # Optional: stop running pose after lock to save compute
        if locked and not RUN_POSE_AFTER_LOCK:
            # noop; we simply don't use pose anymore
            pass

        frames += 1

    t1 = time.time()
    print(f"✅ Done: {frames} frames in {t1 - t0:.2f}s "
          f"({frames / (t1 - t0):.1f} FPS).")

    cap.release()
    writer.release()
    pose.close()

    return output_path
