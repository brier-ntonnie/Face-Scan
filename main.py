import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(
    model_selection=1,  # 0=short-range, 1=long-range
    min_detection_confidence=0.7
)

# Load face template (p2.png)
template = cv2.imread('p2.png', cv2.IMREAD_UNCHANGED)
if template is None:
    print("Error: p2.png not found in project directory!")
    exit()

# Initialize camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

# Get camera resolution
ret, frame = cap.read()
if not ret:
    print("Error: Could not read camera frame")
    exit()

h, w = frame.shape[:2]

# Resize template to 50% of frame width (maintaining aspect ratio)
aspect_ratio = template.shape[1] / template.shape[0]
new_width = w // 2
new_height = int(new_width / aspect_ratio)
template = cv2.resize(template, (new_width, new_height))
template_h, template_w = template.shape[:2]

def overlay_image_alpha(img, img_overlay, pos):
    """Improved overlay function with bounds checking"""
    x, y = pos
    y1, y2 = max(0, y), min(img.shape[0], y + img_overlay.shape[0])
    x1, x2 = max(0, x), min(img.shape[1], x + img_overlay.shape[1])

    alpha = img_overlay[:y2-y1, :x2-x1, 3] / 255.0
    alpha_inv = 1.0 - alpha

    for c in range(0, 3):
        img[y1:y2, x1:x2, c] = (
            alpha * img_overlay[:y2-y1, :x2-x1, c] + 
            alpha_inv * img[y1:y2, x1:x2, c]
        )

# New: Face detection state variables
face_in_position = False
face_detection_time = 0
REQUIRED_DETECTION_TIME = 2  # Seconds to wait before playing video
last_time = cv2.getTickCount() / cv2.getTickFrequency()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    current_time = cv2.getTickCount() / cv2.getTickFrequency()
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    
    # Center position for template
    center_x, center_y = w//2 - template_w//2, h//2 - template_h//2
    
    # Overlay the template
    overlay_image_alpha(frame, template, (center_x, center_y))

    # Face detection
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    face_currently_detected = False

    if results.detections:
        for detection in results.detections:
            mp_drawing.draw_detection(frame, detection)
            
            # Get bounding box
            bbox = detection.location_data.relative_bounding_box
            x_min = int(bbox.xmin * w)
            y_min = int(bbox.ymin * h)
            x_max = x_min + int(bbox.width * w)
            y_max = y_min + int(bbox.height * h)
            
            # Check if face is within template
            if (center_x < x_min < center_x + template_w and
                center_y < y_min < center_y + template_h and
                center_x < x_max < center_x + template_w and
                center_y < y_max < center_y + template_h):
                
                face_currently_detected = True

    # Update face detection timer
    if face_currently_detected:
        if not face_in_position:  # Just entered position
            face_detection_time = current_time
            face_in_position = True
    else:
        face_in_position = False
        face_detection_time = 0

    # Display countdown if face is in position
    if face_in_position:
        time_elapsed = current_time - face_detection_time
        time_remaining = max(0, REQUIRED_DETECTION_TIME - time_elapsed)
        cv2.putText(frame, f"Hold still: {time_remaining:.1f}s", 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Play video after required time
        if time_elapsed >= REQUIRED_DETECTION_TIME:
            print("Playing video...")
            video = cv2.VideoCapture('brier.mp4')
            if video.isOpened():
                while True:
                    ret_vid, frame_vid = video.read()
                    if not ret_vid:
                        break
                    
                    cv2.imshow('Video Playback', frame_vid)
                    if cv2.waitKey(30) & 0xFF == 27:
                        break
                video.release()
                cv2.destroyWindow('Video Playback')
            face_in_position = False

    cv2.imshow('Face Scanner', frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()