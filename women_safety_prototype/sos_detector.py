"""
sos_detector.py
---------------
Uses MediaPipe Pose (pre-trained, auto-downloaded) to detect SOS gestures.

SOS gesture rule:
  Both wrists are raised ABOVE the nose landmark.
  (person holds both hands up — universal distress signal)
"""

import cv2

try:
    import mediapipe as mp
    _mp_pose  = mp.solutions.pose
    _pose     = _mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _mp_draw  = mp.solutions.drawing_utils
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    print(f"[WARN] MediaPipe not available: {e}")
    MEDIAPIPE_AVAILABLE = False


def detect_sos(frame):
    """
    Returns (sos_detected: bool, annotated_frame)
    Draws pose skeleton on the frame if a person is found.
    """
    if not MEDIAPIPE_AVAILABLE or frame is None:
        return False, frame

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = _pose.process(rgb)

    if not result.pose_landmarks:
        return False, frame

    # Draw skeleton
    _mp_draw.draw_landmarks(
        frame,
        result.pose_landmarks,
        _mp_pose.POSE_CONNECTIONS,
        _mp_draw.DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=3),
        _mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1),
    )

    lm = result.pose_landmarks.landmark

    # Landmark indices:
    #   0  = nose
    #   15 = left wrist
    #   16 = right wrist
    # y coordinates: 0.0 = top of frame, 1.0 = bottom
    # So a HIGHER wrist = SMALLER y value
    nose_y    = lm[0].y
    l_wrist_y = lm[15].y
    r_wrist_y = lm[16].y

    sos = (l_wrist_y < nose_y) and (r_wrist_y < nose_y)
    return sos, frame
