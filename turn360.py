import cv2
import mediapipe as mp
import numpy as np
import time

def analyze_existing_video(filename):
    # --- Setup ---
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(filename)
    if not cap.isOpened():
        print(f"Error: Could not open video file {filename}.")
        return {"error": "Video not accessible"}

    # Metrics
    turn_count = 0
    turn_details = []
    pause_times = []
    hip_y_coords, leg_y_coords = [], []
    accumulated_angle, previous_angle = 0, None
    turn_start_video_time, turn_in_progress = None, False
    final_analysis_stop_time = 0.0
    is_pausing, pause_start_time = False, None
    pause_threshold = 0.5

    # --- Loop ---
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or turn_count >= 1:
            break

        elapsed_video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        frame = cv2.resize(frame, (800, 600))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            l_hip, r_hip = lm[mp_pose.PoseLandmark.LEFT_HIP], lm[mp_pose.PoseLandmark.RIGHT_HIP]
            l_ank, r_ank = lm[mp_pose.PoseLandmark.LEFT_ANKLE], lm[mp_pose.PoseLandmark.RIGHT_ANKLE]

            # Compute angle between hips
            hip_vector = np.array([l_hip.x - r_hip.x, l_hip.y - r_hip.y, l_hip.z - r_hip.z])
            current_angle = np.degrees(np.arctan2(hip_vector[0], -hip_vector[2]))

            if previous_angle is None:
                previous_angle = current_angle

            delta_angle = current_angle - previous_angle
            if delta_angle > 180:
                delta_angle -= 360
            elif delta_angle < -180:
                delta_angle += 360

            # Pause detection
            if turn_in_progress:
                angle_change_rate = abs(delta_angle)
                if angle_change_rate < 1:
                    if not is_pausing:
                        pause_start_time = elapsed_video_time
                        is_pausing = True
                elif is_pausing:
                    pause_duration = elapsed_video_time - pause_start_time
                    if pause_duration >= pause_threshold:
                        pause_times.append(pause_duration)
                    is_pausing = False

            accumulated_angle += delta_angle

            # Start detection
            if not turn_in_progress and abs(accumulated_angle) >= 10:
                turn_start_video_time = elapsed_video_time
                turn_in_progress = True

            # Stop detection after one full turn
            if turn_in_progress and abs(accumulated_angle) >= 360:
                turn_end_video_time = elapsed_video_time
                turn_duration = turn_end_video_time - turn_start_video_time
                turn_details.append({
                    "turn_number": turn_count + 1,
                    "start_time": turn_start_video_time,
                    "end_time": turn_end_video_time,
                    "duration": turn_duration
                })
                turn_count += 1
                final_analysis_stop_time = turn_end_video_time
                break

            previous_angle = current_angle
            hip_y_coords.append((l_hip.y + r_hip.y) / 2)
            leg_y_coords.append((l_ank.y + r_ank.y) / 2)

    cap.release()
    pose.close()

    # --- Metrics Calculation ---
    stability_hip_std = float(np.std(hip_y_coords)) if hip_y_coords else 0.0
    stability_leg_std = float(np.std(leg_y_coords)) if leg_y_coords else 0.0

    # --- Structured Result ---
    results_dict = {
        "total_turns_detected": turn_count,
        "turn_details": turn_details,
        "stability_metrics": {
            "hip_fluctuation_std": stability_hip_std,
            "leg_fluctuation_std": stability_leg_std
        },
        "pause_times": pause_times,
        "final_analysis_stop_time": final_analysis_stop_time,
        "status": "SUCCESS" if turn_count > 0 else "INCOMPLETE"
    }

    return results_dict
