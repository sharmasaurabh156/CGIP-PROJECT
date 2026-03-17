import cv2
import numpy as np
import os

# Initialize OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def load_asset(path, size):
    try:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            # Create a placeholder if image not found
            img = np.ones((size[1], size[0], 4), dtype=np.uint8) * 255
            cv2.putText(img, "Missing", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0, 255), 1)
        return img
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return np.ones((size[1], size[0], 4), dtype=np.uint8) * 255

def overlay_image(background, overlay, x, y, overlay_size=None):
    if overlay_size:
        overlay = cv2.resize(overlay, overlay_size)
    
    h, w = overlay.shape[0], overlay.shape[1]
    
    # Ensure we don't go out of bounds
    if y + h > background.shape[0] or x + w > background.shape[1] or x < 0 or y < 0:
        return background
    
    # Extract the alpha channel and create masks
    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
    else:
        alpha = np.ones(overlay.shape[:2], dtype=np.float32)
    
    # Apply overlay with alpha blending
    for c in range(0, 3):
        background[y:y+h, x:x+w, c] = (alpha * overlay[:, :, c] + 
                                      (1 - alpha) * background[y:y+h, x:x+w, c])
    
    return background

def apply_cartoon_filter(frame):
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply median blur to reduce noise
    gray = cv2.medianBlur(gray, 5)
    
    # Detect edges using adaptive threshold
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                 cv2.THRESH_BINARY, 9, 9)
    
    # Apply bilateral filter for cartoon effect
    color = cv2.bilateralFilter(frame, 9, 300, 300)
    
    # Combine edges with color image
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    
    return cartoon

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces

def apply_dog_ears_filter(frame):
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Load and resize dog ears
        dog_ears = load_asset('assets/dog_ears.png', (w, h//2))
        
        # Position ears on top of head
        ear_y = max(0, y - h//2)
        ear_x = max(0, x - w//4)
        
        # Overlay ears
        frame = overlay_image(frame, dog_ears, ear_x, ear_y, 
                             (w + w//2, h//2))
    
    return frame

def apply_glasses_filter(frame):
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Load and resize glasses
        glasses = load_asset('assets/glasses.png', (w, h//3))
        
        # Position glasses on eyes
        glasses_y = y + h//4
        glasses_x = x
        
        # Overlay glasses
        frame = overlay_image(frame, glasses, glasses_x, glasses_y, 
                             (w, h//3))
    
    return frame

def apply_mustache_filter(frame):
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Load and resize mustache
        mustache = load_asset('assets/mustache.png', (w//2, h//6))
        
        # Position mustache under nose
        mustache_y = y + h//2
        mustache_x = x + w//4
        
        # Overlay mustache
        frame = overlay_image(frame, mustache, mustache_x, mustache_y, 
                             (w//2, h//6))
    
    return frame

def apply_crown_filter(frame):
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Load and resize crown
        crown = load_asset('assets/crown.png', (w, h//2))
        
        # Position crown on top of head
        crown_y = max(0, y - h//2)
        crown_x = max(0, x - w//4)
        
        # Overlay crown
        frame = overlay_image(frame, crown, crown_x, crown_y, 
                             (w + w//2, h//2))
    
    return frame

# New filters using OpenCV
def apply_red_glow_filter(frame):
    """Apply a red glow effect around faces"""
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Create a red glow around the face
        center_x = x + w//2
        center_y = y + h//2
        radius = max(w, h) // 2 + 20
        
        # Create a mask for the glow
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (center_x, center_y), radius, 255, -1)
        
        # Create red glow
        glow = frame.copy()
        glow[:, :, 2] = np.minimum(glow[:, :, 2] + 100, 255)  # Increase red channel
        
        # Blend with original frame
        frame = np.where(mask[:, :, np.newaxis] > 0, glow, frame)
    
    return frame

def apply_face_blur_filter(frame):
    """Apply blur effect to faces for privacy"""
    faces = detect_faces(frame)
    
    for (x, y, w, h) in faces:
        # Extract face region
        face_roi = frame[y:y+h, x:x+w]
        
        # Apply blur
        blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 30)
        
        # Put blurred face back
        frame[y:y+h, x:x+w] = blurred_face
    
    return frame

def apply_sketch_filter(frame):
    """Apply pencil sketch effect to the frame"""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    
    inverted_gray = 255 - gray
    
    
    blurred = cv2.GaussianBlur(inverted_gray, (21, 21), 0)
    
    
    inverted_blurred = 255 - blurred
    
    
    sketch = cv2.divide(gray, inverted_blurred, scale=256.0)
    
    
    sketch_bgr = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    
    return sketch_bgr

def save_image(frame, filename_prefix="filtered_image"):
    """Save the current frame as an image"""
    import datetime
    import os
    
    
    if not os.path.exists('saved_images'):
        os.makedirs('saved_images')
    
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"saved_images/{filename_prefix}_{timestamp}.jpg"
    
    
    success = cv2.imwrite(filename, frame)
    
    if success:
        print(f"Image saved successfully: {filename}")
        return filename
    else:
        print("Error: Failed to save image")
        return None

def apply_filter(frame, filter_name):
    if filter_name == "none":
        return frame
    elif filter_name == "dog_ears":
        return apply_dog_ears_filter(frame)
    elif filter_name == "glasses":
        return apply_glasses_filter(frame)
    elif filter_name == "mustache":
        return apply_mustache_filter(frame)
    elif filter_name == "crown":
        return apply_crown_filter(frame)
    elif filter_name == "cartoon":
        return apply_cartoon_filter(frame)
    elif filter_name == "red_glow":
        return apply_red_glow_filter(frame)
    elif filter_name == "face_blur":
        return apply_face_blur_filter(frame)
    elif filter_name == "sketch":
        return apply_sketch_filter(frame)
    else:
        return frame

# Available filters
available_filters = {
    "dog_ears": "Add cute dog ears to your face",
    "glasses": "Add stylish glasses",
    "mustache": "Add a classic mustache",
    "crown": "Become royalty with a crown",
    "cartoon": "Transform into a cartoon character",
    "red_glow": "Add red glow around faces",
    "face_blur": "Blur faces for privacy",
    "sketch": "Apply pencil sketch effect"
}