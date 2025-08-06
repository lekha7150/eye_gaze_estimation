import cv2
import time
import os
import numpy as np

# Import our custom modules
from gaze_tracking import GazeTracker
from keyboard_layout import draw_keyboard, map_gaze_to_key, key_positions, last_face_position, last_gaze_direction

def process_key_click(key, typed_text):
    """
    Process a key click event
    """
    if key is None:
        return typed_text
        
    if key == "Space":
        return typed_text + " "
    elif key == "Del":
        return typed_text[:-1] if typed_text else ""
    elif key == "Shift":
        # Shift key functionality could be implemented here
        return typed_text
    else:
        return typed_text + key

def main():
    # Check if model file exists
    model_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(model_path):
        print(f"Error: The model file '{model_path}' does not exist.")
        print("Please download it from https://github.com/davisking/dlib-models")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    # Try to set webcam resolution to improve performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Get frame dimensions
    _, frame = cap.read()
    if frame is None:
        print("Error: Could not read from webcam.")
        return
        
    frame_height, frame_width = frame.shape[:2]
    
    # Initialize gaze tracker
    gaze_tracker = GazeTracker()
    
    # Variables for typing
    typed_text = ""
    highlighted_key = None
    key_highlight_time = time.time()
    last_click_time = time.time()
    click_cooldown = 1.5  # seconds between clicks (reduced for better responsiveness)
    
    # Minimum time (in seconds) a key must be highlighted before being selected
    MIN_HIGHLIGHT_TIME = 0.2  # Reduced for better responsiveness
    
    # Enable debug mode for more detailed info
    debug_mode = True
    
    print("Eye Gaze Keyboard started. Press 'q' to quit.")
    print("Instructions:")
    print("- Look at keys to highlight them")
    print("- Perform a long blink (1 second) to select the highlighted key")
    print("- Press 'c' to clear typed text")
    print("- Press 'q' to quit")
    print("- Press 'd' to toggle debug mode")
    
    # Create a resizable window
    cv2.namedWindow("Eye Gaze Keyboard", cv2.WINDOW_NORMAL)
    
    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to grab frame")
            break
            
        # Flip the frame horizontally for a more natural view
        frame = cv2.flip(frame, 1)
        
        # Analyze the frame to get gaze direction and blink detection
        gaze_direction, is_clicked, face_position = gaze_tracker.analyze_frame(frame)
        
        # If face is detected
        if face_position and gaze_direction:
            # Map gaze direction to a key on the keyboard
            current_key = map_gaze_to_key(gaze_direction, face_position, frame_width, frame_height)
            
            # Check if the highlighted key has changed
            if current_key != highlighted_key:
                highlighted_key = current_key
                key_highlight_time = time.time()
            
            # If a key has been highlighted for long enough and a click is detected
            if is_clicked and highlighted_key and time.time() - last_click_time > click_cooldown:
                # Only process clicks after key has been highlighted for minimum time
                if time.time() - key_highlight_time > MIN_HIGHLIGHT_TIME:
                    # Process the key click
                    new_text = process_key_click(highlighted_key, typed_text)
                    if new_text != typed_text:  # Only if text changed
                        typed_text = new_text
                        # Add visual indication of click
                        text_x = int(frame_width - 250)
                        text_y = 50
                        cv2.putText(frame, f"Selected: {highlighted_key}", (text_x, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        last_click_time = time.time()  # Reset click timer
            
            # Display debug information about eye gaze vs head movement
            if debug_mode and last_face_position is not None:
                # Calculate head movement
                head_movement_x = abs(face_position[0] - last_face_position[0])
                head_movement_y = abs(face_position[1] - last_face_position[1])
                significant_head_movement = head_movement_x > 10 or head_movement_y > 10
                
                # Detect gaze change
                gaze_changed = gaze_direction != last_gaze_direction
                
                # Determine if movement is from head or eye gaze
                eye_gaze_movement = gaze_changed and not significant_head_movement
                
                # Display gaze info
                cv2.putText(frame, f"Gaze: {gaze_direction}", (10, 120),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(frame, f"Head Movement: {significant_head_movement}", (10, 150),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(frame, f"Eye Movement: {eye_gaze_movement}", (10, 180),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw the keyboard with the currently highlighted key
        frame = draw_keyboard(frame, highlight=highlighted_key, typed_text=typed_text)
        
        # Display text showing current status
        status_text = "Looking" if face_position else "No face detected"
        status_x = int(frame_width - 200)
        status_y = 100
        cv2.putText(frame, status_text, (status_x, status_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Display the frame
        cv2.imshow("Eye Gaze Keyboard", frame)
        
        # Check for keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Clear typed text
            typed_text = ""
        elif key == ord('d'):
            # Toggle debug mode
            debug_mode = not debug_mode
            print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 