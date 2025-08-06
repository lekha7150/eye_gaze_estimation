import cv2
import numpy as np

# Define the keyboard layout
keys = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Shift", "Z", "X", "C", "V", "B", "N", "M", "Del"],
    ["Space"]
]

# Store key positions for gaze mapping
key_positions = {}
# Store the last selected key for stability
last_selected_key = None
# Time the current key has been focused
key_focus_time = 0
# Last time the key selection changed
last_key_change_time = 0
# Previous face position to differentiate between head and eye movement
last_face_position = None
# Previous gaze direction
last_gaze_direction = "CENTER"

def draw_keyboard(frame, highlight=None, typed_text=""):
    """
    Draw an on-screen keyboard on the given frame
    
    Parameters:
    - frame: The video frame to draw on
    - highlight: The key to highlight (if any)
    - typed_text: Text that has been typed so far
    
    Returns:
    - Modified frame with keyboard drawn
    """
    global key_positions
    key_positions = {}
    
    # Get frame dimensions to ensure keyboard fits
    frame_height, frame_width = frame.shape[:2]
    
    # Define key dimensions and start position
    key_w, key_h = 50, 50  # Reduced key size
    # Calculate start_x to center the keyboard
    total_width = 11 * key_w + 10 * 10  # 11 keys max width (top row) + 10 spaces
    start_x = max(10, (frame_width - total_width) // 2)
    start_y = frame_height - 260  # Position keyboard lower
    
    # Draw text display area
    cv2.rectangle(frame, (int(start_x), int(start_y - 100)), (int(start_x + 700), int(start_y - 40)), (255, 255, 255), -1)
    cv2.rectangle(frame, (int(start_x), int(start_y - 100)), (int(start_x + 700), int(start_y - 40)), (0, 0, 0), 2)
    if typed_text:
        cv2.putText(frame, typed_text[-40:], (int(start_x + 10), int(start_y - 60)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Draw keyboard
    for i, row in enumerate(keys):
        x_offset = 0
        # Add offset to center non-full rows
        row_width = sum([key_w * (4 if k == "Space" else 1.5 if k in ["Shift", "Del"] else 1) for k in row]) + 10 * (len(row) - 1)
        row_start_x = start_x
        if row_width < total_width:
            row_start_x += (total_width - row_width) // 2
            
        for j, key in enumerate(row):
            # Adjust key width for special keys
            if key == "Space":
                current_key_w = key_w * 4
            elif key == "Shift" or key == "Del":
                current_key_w = key_w * 1.5
            else:
                current_key_w = key_w
                
            # Calculate key position
            x = int(row_start_x + x_offset)
            y = int(start_y + i * (key_h + 10))
            w = int(current_key_w)
            h = int(key_h)
            
            # Set key color (highlight if selected)
            color = (200, 200, 200)  # Default gray
            if highlight == key:
                color = (0, 255, 0)  # Green when highlighted
                
            # Draw key with proper integer coordinates
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)
            
            # Center text on key
            text_size = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = int(x + (w - text_size[0]) / 2)
            text_y = int(y + (h + text_size[1]) / 2)
            
            cv2.putText(frame, key, (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Store key position for gaze mapping
            key_positions[key] = (x, y, w, h)
            
            # Update x_offset for next key
            x_offset += w + 10
    
    return frame

def get_key_at_position(x, y):
    """
    Get the key at the given position (if any)
    """
    for key, (key_x, key_y, key_w, key_h) in key_positions.items():
        if (key_x <= x <= key_x + key_w) and (key_y <= y <= key_y + key_h):
            return key
    return None

def map_gaze_to_key(gaze_direction, face_position, frame_width, frame_height):
    """
    Map gaze direction to a key on the keyboard
    Enhanced to prioritize eye gaze over head movement
    """
    global last_selected_key, key_focus_time, last_key_change_time, last_face_position, last_gaze_direction
    
    import time
    current_time = time.time()
    
    # Extract face position
    face_x, face_y = face_position
    
    # Handle first frame case
    if last_face_position is None:
        last_face_position = face_position
    
    # Calculate head movement between frames
    head_movement_x = abs(face_x - last_face_position[0])
    head_movement_y = abs(face_y - last_face_position[1])
    significant_head_movement = head_movement_x > 10 or head_movement_y > 10
    
    # Detect gaze change
    gaze_changed = gaze_direction != last_gaze_direction
    
    # Determine if movement is from head or eye gaze
    eye_gaze_movement = gaze_changed and not significant_head_movement
    
    # Always update last positions for next frame
    last_face_position = face_position
    last_gaze_direction = gaze_direction
    
    # Default to current row and position
    vertical_position = face_y / frame_height
    
    # Map vertical position to rows - based mainly on face position
    if vertical_position < 0.35:
        row_idx = 0  # Top row
    elif vertical_position < 0.55:
        row_idx = 1  # Second row
    elif vertical_position < 0.75:
        row_idx = 2  # Third row
    else:
        row_idx = 3  # Bottom row (space)
    
    # Get the number of keys in the current row
    row_length = len(keys[row_idx])
    
    # Initialize key index based on face position (center of row)
    base_idx = int(row_length / 2)
    
    # If we have a previous key selection in the same row,
    # use it as our starting point instead of face position
    if last_selected_key:
        # Find what row the last key was in
        for i, row in enumerate(keys):
            if last_selected_key in row:
                last_row_idx = i
                last_key_idx = row.index(last_selected_key)
                
                # If still in the same row, use the last key as base
                if last_row_idx == row_idx:
                    base_idx = last_key_idx
                break
    
    # Apply offset based on gaze direction
    # Stronger offset for eye gaze, smaller for head movement
    if eye_gaze_movement:
        # Pure eye gaze movement gets strong offset
        if gaze_direction == "LEFT":
            gaze_offset = -3  # Move left 3 keys
        elif gaze_direction == "RIGHT":
            gaze_offset = 3   # Move right 3 keys
        else:
            gaze_offset = 0   # No movement for center
    else:
        # Head movement gets smaller offset
        if gaze_direction == "LEFT":
            gaze_offset = -1  # Move left 1 key
        elif gaze_direction == "RIGHT":
            gaze_offset = 1   # Move right 1 key
        else:
            gaze_offset = 0   # No movement for center
    
    # Calculate final key index with emphasis on gaze direction
    key_idx = base_idx + gaze_offset
    
    # Clamp to valid range for the row
    key_idx = max(0, min(key_idx, row_length - 1))
    
    # Get the key at the determined position
    current_key = keys[row_idx][key_idx]
    
    # Apply smoothing to prevent rapid key changes
    # Only change keys if gazing at the new key for at least 150ms
    if current_key != last_selected_key:
        # If this is a new key, record the time of change
        if current_time - last_key_change_time > 0.15:  # 150ms debounce (reduced for responsiveness)
            last_selected_key = current_key
            key_focus_time = current_time
            last_key_change_time = current_time
    else:
        # If the key is the same, update its focus time
        key_focus_time = current_time
    
    # Display gaze tracking info on screen
    # This text will be added in the main loop instead as we need a valid frame
    # cv2.putText(img=None, text=f"Gaze: {gaze_direction}, Eye: {eye_gaze_movement}", org=(10, 120), 
    #             fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(255, 0, 0), thickness=1)
    
    return last_selected_key if last_selected_key else current_key 