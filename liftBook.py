# analyze_fist_up_down_from_video.py (no UI, returns metrics)
import os
import cv2
import mediapipe as mp
import time
import math

# --- Fist Detection Heuristic Parameters ---
THUMB_PROXIMITY_THRESHOLD = 0.08  # normalized distance
MIN_PROXIMITY_CHECKS = 2

# --- State Definitions for Sequential Logic ---
STATE_WAIT_FOR_FIST                   = 0
STATE_FIST_CONFIRMED_WAIT_FOR_UP      = 1
STATE_HAND_UP_CONFIRMED_WAIT_FOR_DOWN = 2
STATE_SEQUENCE_COMPLETE               = 3

# Helper: Euclidean distance between two MediaPipe landmarks
def calculate_distance(lm1, lm2):
    return math.sqrt((lm1.x - lm2.x)**2 + (lm1.y - lm2.y)**2 + (lm1.z - lm2.z)**2)

def analyze_video_sequential_checks(video_path):
    """
    Analyze a pre-recorded video for a 3-step sequence:
      1) Thumb tip close to index & middle tips (trigger),
      2) Then hand above shoulder,
      3) Then hand below shoulder (stop timer).

    Returns:
        dict with:
          - status: "ok" | "error"
          - final_state (int)
          - initial_trigger_detected (bool)
          - start_time_s (float | None)  # when trigger detected (video time)
          - end_time_s (float | None)    # when hand returned below shoulder
          - duration_s (float | None)    # end - start if completed
          - t_trigger_s / t_up_s / t_down_s (timestamps for each check, if observed)
    """
    if not os.path.exists(video_path):
        return {"status": "error", "message": f"File not found: {video_path}"}

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1
    )
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        hands.close(); pose.close()
        return {"status": "error", "message": f"Could not open video: {video_path}"}

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    # ---- State & timing ----
    current_state = STATE_WAIT_FOR_FIST
    initial_fist_detected_ever = False

    start_event_time = None        # when trigger (fist) detected
    sequence_end_time = None       # when hand returns below shoulder
    t_trigger_s = None
    t_up_s = None
    t_down_s = None

    # Main loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # End of video

        # If sequence completed, stop
        if current_state == STATE_SEQUENCE_COMPLETE:
            break

        current_video_time = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Pose: shoulders ---
        pose_results = pose.process(rgb_frame)
        shoulder_y_reference = None  # in pixels
        if pose_results.pose_landmarks:
            left_shoulder  = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            shoulder_y_left  = left_shoulder.y  * frame_height
            shoulder_y_right = right_shoulder.y * frame_height
            # Use the higher (visually higher on screen = smaller y) shoulder as reference
            shoulder_y_reference = min(shoulder_y_left, shoulder_y_right)

        # --- Hands & trigger ---
        hands_results = hands.process(rgb_frame)
        is_fist_closed_in_frame = False
        hand_wrist_y = -1

        if hands_results.multi_hand_landmarks:
            # We only need one hand for this sequence; take the first detected.
            hand_landmarks = hands_results.multi_hand_landmarks[0]

            if current_state == STATE_WAIT_FOR_FIST:
                thumb_tip  = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip  = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

                proximity_checks = 0
                if calculate_distance(thumb_tip, index_tip)  < THUMB_PROXIMITY_THRESHOLD:
                    proximity_checks += 1
                if calculate_distance(thumb_tip, middle_tip) < THUMB_PROXIMITY_THRESHOLD:
                    proximity_checks += 1

                if proximity_checks >= MIN_PROXIMITY_CHECKS:
                    is_fist_closed_in_frame = True
                    initial_fist_detected_ever = True

            hand_wrist_y = int(hand_landmarks.landmark[mp_hands.HandLandmark.WRIST].y * frame_height)

        # --- State machine (no drawing) ---
        if current_state == STATE_WAIT_FOR_FIST:
            if is_fist_closed_in_frame:
                current_state = STATE_FIST_CONFIRMED_WAIT_FOR_UP
                start_event_time = current_video_time
                t_trigger_s = current_video_time

        elif current_state == STATE_FIST_CONFIRMED_WAIT_FOR_UP:
            if shoulder_y_reference is not None and hand_wrist_y != -1:
                # Hand above shoulder?
                if hand_wrist_y < shoulder_y_reference:
                    current_state = STATE_HAND_UP_CONFIRMED_WAIT_FOR_DOWN
                    t_up_s = current_video_time

        elif current_state == STATE_HAND_UP_CONFIRMED_WAIT_FOR_DOWN:
            if shoulder_y_reference is not None and hand_wrist_y != -1:
                # Hand returned below shoulder?
                if hand_wrist_y >= shoulder_y_reference:
                    current_state = STATE_SEQUENCE_COMPLETE
                    sequence_end_time = current_video_time
                    t_down_s = current_video_time

        elif current_state == STATE_SEQUENCE_COMPLETE:
            # nothing more to do
            pass

    # Cleanup
    cap.release()
    hands.close()
    pose.close()

    # Prepare results
    completed = (current_state == STATE_SEQUENCE_COMPLETE and
                 start_event_time is not None and sequence_end_time is not None)

    result = {
        "status": "ok",
        "final_state": current_state,
        "initial_trigger_detected": initial_fist_detected_ever,
        "start_time_s": start_event_time,
        "end_time_s": sequence_end_time,
        "duration_s": (sequence_end_time - start_event_time) if completed else None,
        "t_trigger_s": t_trigger_s,
        "t_up_s": t_up_s,
        "t_down_s": t_down_s,
        "completed": completed
    }
    return result
