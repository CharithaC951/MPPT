import cv2
import mediapipe as mp
import math
import time

# --- Configuration and Constants ---

# MediaPipe Pose setup
mp_pose = mp.solutions.pose

# Landmark indices (Used for Flexibility Test)
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

# Thresholds (Normalized coordinates, 0.0 at top, 1.0 at bottom)
HAND_FOOT_Y_PROXIMITY_THRESHOLD = 0.04
STAND_UP_HIP_ANGLE_MIN = 160.0

# --- Utility Functions (Analysis specific) ---

def calculate_angle(a, b, c):
    """Calculates the angle (in degrees) between three points (landmarks)."""
    a = [a.x, a.y]
    b = [b.x, b.y]
    c = [c.x, c.y]

    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = math.degrees(abs(radians))

    if angle > 180.0:
        angle = 360 - angle
        
    return angle

# --- Analysis Functions (Task-Specific Logic) ---

def analyze_flexibility_from_video(video_filepath):
    """
    Analyzes an existing video file silently to determine flexibility score 
    based on T_start to T_stand_up (T_END). Returns a dictionary of metrics.
    
    NOTE: This function implements the logic for Task ID 1 (Lift a Book / Flexibility Test).
    """
    print(f"Starting Flexibility Analysis on {video_filepath}")
    cap = cv2.VideoCapture(video_filepath)
    if not cap.isOpened():
        return {"task_status": "FAILED", "failure_reason": "Could not open downloaded video file."}

    # Initialize state variables
    initial_position_established = False
    initial_timestamp_sec = None 
    reach_completion_timestamp_sec = None
    stood_back_up_timestamp_sec = None 
    is_reach_complete = False
    is_stood_back_up = False
    frame_count = 0

    # Initialize MediaPipe Pose with heavy model (model_complexity=2)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=2) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            timestamp_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                try:
                    # Get Landmarks
                    l_wrist_y = landmarks[LEFT_WRIST].y
                    r_wrist_y = landmarks[RIGHT_WRIST].y
                    l_ankle_y = landmarks[LEFT_ANKLE].y
                    r_ankle_y = landmarks[RIGHT_ANKLE].y
                    
                    l_shoulder, l_hip, l_knee = landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP], landmarks[LEFT_KNEE]
                    r_shoulder, r_hip, r_knee = landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP], landmarks[RIGHT_KNEE]

                    # 1. Establish initial stable position (T_START)
                    if not initial_position_established and frame_count > 10:
                        initial_position_established = True
                        initial_timestamp_sec = timestamp_sec

                    if initial_position_established:
                        # 2. Phase 1: Detect Completed Reach/Bent (T_COMPLETED_REACH)
                        if not is_reach_complete:
                            is_left_near_foot = abs(l_wrist_y - l_ankle_y) < HAND_FOOT_Y_PROXIMITY_THRESHOLD
                            is_right_near_foot = abs(r_wrist_y - r_ankle_y) < HAND_FOOT_Y_PROXIMITY_THRESHOLD
                            
                            if is_left_near_foot or is_right_near_foot:
                                is_reach_complete = True
                                reach_completion_timestamp_sec = timestamp_sec

                        # 3. Phase 2: Detect Stand Back Up (T_END) - Requires reach to be complete
                        if is_reach_complete and not is_stood_back_up:
                            l_hip_angle = calculate_angle(l_knee, l_hip, l_shoulder)
                            r_hip_angle = calculate_angle(r_knee, r_hip, r_shoulder)
                            
                            is_fully_extended = (l_hip_angle >= STAND_UP_HIP_ANGLE_MIN and r_hip_angle >= STAND_UP_HIP_ANGLE_MIN)
                            
                            if is_fully_extended:
                                is_stood_back_up = True
                                stood_back_up_timestamp_sec = timestamp_sec
                                break # Analysis complete

                except Exception:
                    # Silently ignore frame errors, but log for debugging in production
                    pass

    cap.release()

    # --- Final Score Calculation and Result Formatting ---
    if initial_timestamp_sec and is_reach_complete and is_stood_back_up:
        final_time = stood_back_up_timestamp_sec - initial_timestamp_sec
        final_score = 0
        
        # Apply scoring metrics
        if final_time <= 2.0:
            final_score = 4
        elif final_time <= 4.0:
            final_score = 3
        elif final_time <= 6.0:
            final_score = 2
        else:
            final_score = 1
            
        return {
            "task_status": "COMPLETED",
            "final_score": final_score,
            "total_time_sec": round(final_time, 2),
            "t_start_sec": round(initial_timestamp_sec, 2),
            "t_reach_sec": round(reach_completion_timestamp_sec, 2),
            "t_end_sec": round(stood_back_up_timestamp_sec, 2),
        }
    
    else:
        # Failure case
        failure_reason = "Analysis failed: Incomplete task execution."
        if not initial_position_established:
            failure_reason = "Could not detect a stable starting position (T_START)."
        elif not is_reach_complete:
            failure_reason = "Reach Completion not achieved (Hand not near foot level)."
        elif not is_stood_back_up:
            failure_reason = f"Did not stand back up (Hip Angle < {STAND_UP_HIP_ANGLE_MIN}°) before video ended."

        return {
            "task_status": "FAILED",
            "final_score": 0,
            "total_time_sec": None,
            "failure_reason": failure_reason,
        }
