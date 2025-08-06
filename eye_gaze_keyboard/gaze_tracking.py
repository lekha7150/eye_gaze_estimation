import cv2
import numpy as np
import time
import math
from utils import get_landmarks, get_eye_region, eye_aspect_ratio, extract_eye, estimate_gaze, find_pupil
import dlib
import os
import sys
from collections import deque
from collections import Counter

# Define constants
LEFT_EYE_POINTS = list(range(36, 42))  # Facial landmarks for left eye
RIGHT_EYE_POINTS = list(range(42, 48))  # Facial landmarks for right eye
EAR_THRESHOLD = 0.25  # Eye Aspect Ratio threshold for blink detection
BLINK_DURATION_THRESHOLD = 0.8  # Duration in seconds for a long blink

class GazeTracker:
    def __init__(self, face_detector=None, landmark_predictor=None):
        """Initialize the gaze tracker with optional detector and predictor"""
        if face_detector is None:
            self.detector = dlib.get_frontal_face_detector()
        else:
            self.detector = face_detector
            
        if landmark_predictor is None:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                      "shape_predictor_68_face_landmarks.dat")
            if not os.path.isfile(model_path):
                print(f"Error: Could not find shape predictor at {model_path}")
                print("Please download the shape predictor model and place it in the correct location.")
                print("Download: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
                print("Then extract it to the application directory.")
                sys.exit(1)
            self.predictor = dlib.shape_predictor(model_path)
        else:
            self.predictor = landmark_predictor
        
        # State variables
        self.frame = None
        self.face_landmarks = None
        self.left_eye = None
        self.right_eye = None
        self.left_pupil = None
        self.right_pupil = None
        
        # Gaze state with hysteresis and confidence
        self.gaze_direction = "CENTER"
        self.gaze_confidence = 0.0
        self.gaze_history = deque(maxlen=5)  # Store last 5 gaze directions for stability
        
        # Blink detection
        self.blink_detector = BlinkDetector()
        self.is_blinking = False
        self.blink_history = deque(maxlen=30)  # Track blinks over time
        
        # Debug mode
        self.debug = False
        self.debug_images = []

    def analyze(self, frame, debug=False):
        """
        Analyze a frame to track gaze direction
        Returns: gaze direction as string (LEFT, RIGHT, UP, DOWN, CENTER)
        """
        if frame is None:
            return None
            
        self.debug = debug
        self.debug_images = []
        self.frame = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect face
        faces = self.detector(gray)
        if len(faces) == 0:
            # No face detected
            return None
        
        # Get face landmarks
        # Use the first face for simplicity
        face = faces[0]
        self.face_landmarks = self.predictor(gray, face)
        
        # Extract eye regions
        self.left_eye, left_eye_rect = extract_eye(gray, self.face_landmarks, 0)
        self.right_eye, right_eye_rect = extract_eye(gray, self.face_landmarks, 1)
        
        # Check for blink
        self.is_blinking = self.blink_detector.check_blink(self.face_landmarks)
        self.blink_history.append(1 if self.is_blinking else 0)
        
        # If blinking, maintain previous gaze direction
        if self.is_blinking:
            if debug:
                self._draw_debug_info(frame, left_eye_rect, right_eye_rect)
            return self.gaze_direction
        
        # Get pupil positions
        left_pupil_data = utils.find_pupil(self.left_eye)
        right_pupil_data = utils.find_pupil(self.right_eye)
        
        self.left_pupil = left_pupil_data[0] if left_pupil_data else None
        self.right_pupil = right_pupil_data[0] if right_pupil_data else None
        
        # Calculate gaze direction
        gaze_dir = self.estimate_gaze_direction()
        
        if debug:
            self._draw_debug_info(frame, left_eye_rect, right_eye_rect)
            
        return gaze_dir
    
    def _enhance_movement(self, normalized_pos, sensitivity=2.5, center_deadzone=0.05):
        """
        Apply a non-linear transformation to exaggerate small eye movements.
        This makes the gaze tracking more responsive to subtle movements.
        
        Args:
            normalized_pos: Normalized position in [0, 1] where 0.5 is center
            sensitivity: How much to exaggerate the movement (higher = more sensitive)
            center_deadzone: Size of deadzone around center (prevents jitter for tiny movements)
            
        Returns:
            Enhanced normalized position in [0, 1]
        """
        # Apply deadzone around center point (0.5)
        centered_pos = normalized_pos - 0.5
        
        # Skip enhancement if within deadzone
        if abs(centered_pos) <= center_deadzone:
            return normalized_pos
        
        # Calculate sign of the position (direction)
        sign = 1 if centered_pos > 0 else -1
        
        # Apply non-linear enhancement (cubic function gives more movement as you get farther from center)
        # Remove deadzone from magnitude before applying enhancement
        magnitude = abs(centered_pos) - center_deadzone
        
        # Apply enhancement with sensitivity
        enhanced_magnitude = magnitude ** (1/sensitivity)
        
        # Scale enhanced magnitude back to 0-0.5 range (accounting for deadzone)
        max_magnitude = 0.5 - center_deadzone
        scaled_magnitude = enhanced_magnitude * (max_magnitude / (max_magnitude ** (1/sensitivity)))
        
        # Add deadzone back and apply original sign
        return 0.5 + (scaled_magnitude + center_deadzone) * sign
    
    def _calculate_pupil_position(self, eye, pupil_center):
        """
        Calculate the normalized pupil position with enhanced sensitivity
        
        Args:
            eye: The eye image
            pupil_center: The (x,y) pupil center coordinates
            
        Returns:
            (x_ratio, y_ratio): Normalized positions with enhanced sensitivity
        """
        if eye is None or pupil_center is None:
            return 0.5, 0.5  # Default to center
            
        height, width = eye.shape
        
        # Get raw normalized position (0 to 1, with 0.5 at center)
        raw_x_ratio = pupil_center[0] / width
        raw_y_ratio = pupil_center[1] / height
        
        # Apply the enhancement to exaggerate small movements
        enhanced_x = self._enhance_movement(raw_x_ratio, sensitivity=2.0, center_deadzone=0.03)
        enhanced_y = self._enhance_movement(raw_y_ratio, sensitivity=1.8, center_deadzone=0.04)
        
        return enhanced_x, enhanced_y
    
    def estimate_gaze_direction(self):
        """
        Estimate gaze direction using both eyes with hysteresis for stability
        Returns: direction string (LEFT, RIGHT, UP, DOWN, CENTER)
        """
        # Default to CENTER if eyes not available
        if self.left_eye is None and self.right_eye is None:
            self.gaze_confidence = 0.0
            return "CENTER"
            
        # Calculate normalized pupil positions with enhancement
        if self.left_pupil:
            left_x, left_y = self._calculate_pupil_position(self.left_eye, self.left_pupil)
        else:
            left_x, left_y = 0.5, 0.5  # Default to center
            
        if self.right_pupil:
            right_x, right_y = self._calculate_pupil_position(self.right_eye, self.right_pupil)
        else:
            right_x, right_y = 0.5, 0.5  # Default to center
            
        # Average the positions from both eyes when available
        if self.left_pupil and self.right_pupil:
            # Both eyes detected - higher confidence
            x_ratio = (left_x + right_x) / 2
            y_ratio = (left_y + right_y) / 2
            confidence_factor = 1.0
        elif self.left_pupil:
            # Only left eye detected - medium confidence
            x_ratio = left_x
            y_ratio = left_y
            confidence_factor = 0.7
        elif self.right_pupil:
            # Only right eye detected - medium confidence
            x_ratio = right_x
            y_ratio = right_y
            confidence_factor = 0.7
        else:
            # No pupils detected - low confidence
            x_ratio = 0.5
            y_ratio = 0.5
            confidence_factor = 0.0
        
        # Store raw values for debug visualization
        self.raw_gaze_position = (x_ratio, y_ratio)
        
        # Determine gaze direction with extreme sensitivity
        # Very small thresholds to detect even slight eye movements
        if x_ratio < 0.45:  # Looking left
            new_direction = "LEFT"
            # Calculate deviation from center
            deviation = abs(0.5 - x_ratio) / 0.05  # Normalize to [0, 1] for 0.45-0.5 range
            confidence = min(1.0, deviation) * confidence_factor
        elif x_ratio > 0.55:  # Looking right
            new_direction = "RIGHT"
            deviation = abs(x_ratio - 0.5) / 0.05  # Normalize to [0, 1] for 0.5-0.55 range
            confidence = min(1.0, deviation) * confidence_factor
        elif y_ratio < 0.45:  # Looking up
            new_direction = "UP"
            deviation = abs(0.5 - y_ratio) / 0.05
            confidence = min(1.0, deviation) * confidence_factor
        elif y_ratio > 0.55:  # Looking down
            new_direction = "DOWN"
            deviation = abs(y_ratio - 0.5) / 0.05
            confidence = min(1.0, deviation) * confidence_factor
        else:
            new_direction = "CENTER"
            # When in center, confidence is based on how close to perfect center
            center_dist = math.sqrt((x_ratio - 0.5)**2 + (y_ratio - 0.5)**2)
            confidence = max(0, 1.0 - center_dist / 0.05) * confidence_factor
        
        # Add to history
        self.gaze_history.append(new_direction)
        
        # Apply hysteresis for stability
        # Only change direction if:
        # 1. New direction is consistent (appears multiple times in history)
        # 2. Confidence is sufficiently high
        
        # Count occurrences in history
        direction_counts = Counter(self.gaze_history)
        
        # Get the most common direction
        most_common = direction_counts.most_common(1)
        if most_common:
            most_common_dir, count = most_common[0]
            # Change direction if consistently detected or very high confidence
            if (count >= 3 and most_common_dir != self.gaze_direction) or confidence > 0.8:
                self.gaze_direction = most_common_dir
        
        self.gaze_confidence = confidence
        return self.gaze_direction
    
    def _draw_debug_info(self, frame, left_eye_rect, right_eye_rect):
        """
        Draw debug visualization information on the frame
        """
        debug_frame = frame.copy()
        
        # Draw eye rectangles
        left_x, left_y, left_w, left_h = left_eye_rect
        right_x, right_y, right_w, right_h = right_eye_rect
        
        cv2.rectangle(debug_frame, (left_x, left_y), (left_x + left_w, left_y + left_h), (0, 255, 0), 1)
        cv2.rectangle(debug_frame, (right_x, right_y), (right_x + right_w, right_y + right_h), (0, 255, 0), 1)
        
        # Draw pupil positions
        if self.left_pupil:
            # Convert relative eye position to frame position
            frame_left_pupil_x = left_x + self.left_pupil[0]
            frame_left_pupil_y = left_y + self.left_pupil[1]
            cv2.circle(debug_frame, (frame_left_pupil_x, frame_left_pupil_y), 3, (0, 0, 255), -1)
        
        if self.right_pupil:
            frame_right_pupil_x = right_x + self.right_pupil[0]
            frame_right_pupil_y = right_y + self.right_pupil[1]
            cv2.circle(debug_frame, (frame_right_pupil_x, frame_right_pupil_y), 3, (0, 0, 255), -1)
        
        # Draw gaze direction information
        gaze_text = f"Gaze: {self.gaze_direction} ({self.gaze_confidence:.2f})"
        cv2.putText(debug_frame, gaze_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw blink status
        blink_text = "BLINK" if self.is_blinking else "OPEN"
        blink_color = (0, 0, 255) if self.is_blinking else (0, 255, 0)
        cv2.putText(debug_frame, blink_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, blink_color, 2)
        
        # Draw gaze direction arrow
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        arrow_length = 50
        
        # Calculate arrow endpoint based on gaze direction
        if self.gaze_direction == "LEFT":
            end_x = center_x - arrow_length
            end_y = center_y
        elif self.gaze_direction == "RIGHT":
            end_x = center_x + arrow_length
            end_y = center_y
        elif self.gaze_direction == "UP":
            end_x = center_x
            end_y = center_y - arrow_length
        elif self.gaze_direction == "DOWN":
            end_x = center_x
            end_y = center_y + arrow_length
        else:  # CENTER
            end_x = center_x
            end_y = center_y
        
        # Draw a circle at center point
        cv2.circle(debug_frame, (center_x, center_y), 5, (255, 255, 255), -1)
        
        # Draw the arrow if not in center
        if self.gaze_direction != "CENTER":
            # Scale arrow length by confidence
            adjusted_end_x = int(center_x + (end_x - center_x) * self.gaze_confidence)
            adjusted_end_y = int(center_y + (end_y - center_y) * self.gaze_confidence)
            
            # Draw arrow
            cv2.arrowedLine(debug_frame, (center_x, center_y), 
                         (adjusted_end_x, adjusted_end_y), 
                         (0, 255, 255), 2, tipLength=0.3)
        
        # Draw normalized position coordinate if available
        if hasattr(self, 'raw_gaze_position'):
            pos_x, pos_y = self.raw_gaze_position
            pos_text = f"Position: ({pos_x:.2f}, {pos_y:.2f})"
            cv2.putText(debug_frame, pos_text, (10, 90), 
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Add to debug images
        self.debug_images.append(("Debug View", debug_frame))
        
        # Add eye images to debug
        if self.left_eye is not None:
            # Convert grayscale to BGR for display
            left_eye_color = cv2.cvtColor(self.left_eye, cv2.COLOR_GRAY2BGR)
            left_eye_large = cv2.resize(left_eye_color, (left_eye_color.shape[1] * 2, left_eye_color.shape[0] * 2))
            
            # Draw pupil on eye image
            if self.left_pupil:
                pupil_x, pupil_y = self.left_pupil
                # Scale coordinates for the resized eye image
                cv2.circle(left_eye_large, (pupil_x * 2, pupil_y * 2), 2, (0, 0, 255), -1)
            
            self.debug_images.append(("Left Eye", left_eye_large))
            
        if self.right_eye is not None:
            right_eye_color = cv2.cvtColor(self.right_eye, cv2.COLOR_GRAY2BGR)
            right_eye_large = cv2.resize(right_eye_color, (right_eye_color.shape[1] * 2, right_eye_color.shape[0] * 2))
            
            if self.right_pupil:
                pupil_x, pupil_y = self.right_pupil
                # Scale coordinates for the resized eye image
                cv2.circle(right_eye_large, (pupil_x * 2, pupil_y * 2), 2, (0, 0, 255), -1)
                
            self.debug_images.append(("Right Eye", right_eye_large))
       
    def get_debug_images(self):
        """
        Return all debug images
        """
        return self.debug_images 