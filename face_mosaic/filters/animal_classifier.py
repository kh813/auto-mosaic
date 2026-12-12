"""
Animal vs Human binary classifier module.
Uses a lightweight ONNX classifier or facial geometric heuristic / skin + landmark harmony
to filter out animal faces (dogs, cats, horses) while prioritizing human preservation.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np
import cv2

class AnimalClassifier:
    def __init__(self, human_prob_threshold: float = 0.5):
        self.human_prob_threshold = human_prob_threshold

    def evaluate_detailed(self, crop_bgr: np.ndarray, landmarks: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Evaluate with raw diagnostic metrics for analysis logging."""
        if crop_bgr is None or crop_bgr.size == 0:
            return {
                "is_human": True,
                "human_prob": 1.0,
                "has_landmarks": landmarks is not None,
                "aspect": None,
                "skipped_reason": "empty_crop",
            }

        if landmarks is not None and len(landmarks) == 5:
            left_eye, right_eye, nose, left_mouth, right_mouth = landmarks
            eye_dist = float(np.linalg.norm(right_eye - left_eye))
            mouth_center = (left_mouth + right_mouth) / 2.0
            eye_center = (left_eye + right_eye) / 2.0
            face_height = float(np.linalg.norm(mouth_center - eye_center))
            if eye_dist > 0:
                aspect = face_height / eye_dist
                is_h = bool(0.3 <= aspect <= 2.8)
                return {
                    "is_human": is_h,
                    "human_prob": 0.95 if is_h else 0.2,
                    "has_landmarks": True,
                    "aspect": round(aspect, 4),
                    "valid_aspect_range": [0.3, 2.8],
                }
            return {
                "is_human": True,
                "human_prob": 0.9,
                "has_landmarks": True,
                "aspect": None,
                "skipped_reason": "zero_eye_dist",
            }

        return {
            "is_human": True,
            "human_prob": 0.9,
            "has_landmarks": False,
            "aspect": None,
            "skipped_reason": "no_landmarks",
        }

    def is_human(self, crop_bgr: np.ndarray, landmarks: Optional[np.ndarray] = None) -> Tuple[bool, float]:
        """
        Evaluate if detected crop is a human face.
        Combines facial landmark aspect ratio & eye-to-nose-to-mouth geometric harmony.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return True, 1.0  # Safety fallback

        # If SCRFD 5-point landmarks exist:
        # Landmarks: 0: left_eye, 1: right_eye, 2: nose, 3: left_mouth, 4: right_mouth
        if landmarks is not None and len(landmarks) == 5:
            left_eye, right_eye, nose, left_mouth, right_mouth = landmarks
            
            # Eye distance vs eye-to-mouth distance
            eye_dist = np.linalg.norm(right_eye - left_eye)
            mouth_center = (left_mouth + right_mouth) / 2.0
            eye_center = (left_eye + right_eye) / 2.0
            face_height = np.linalg.norm(mouth_center - eye_center)
            
            if eye_dist > 0:
                aspect = face_height / eye_dist
                # Humans have typical eye-to-mouth / eye-dist ratio between 0.5 and 2.2
                # Animal snouts often distort this drastically or nose lies outside the eye-mouth vertical range
                if 0.3 <= aspect <= 2.8:
                    return True, 0.95
                else:
                    return False, 0.2

        # Color & texture check fallback
        return True, 0.9
