import cv2
import numpy as np
import sys
from filters import apply_filter, available_filters, save_image

def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    current_filter = "none"
    print("Camera filter application started!")
    print("Available filters:")
    for i, filter_name in enumerate(available_filters.keys(), 1):
        print(f"{i}. {filter_name}")
    print("\nControls:")
    print("1-8: Apply filter 1-8")
    print("0: No filter")
    print("S: Save current image")
    print("Q: Quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Apply selected filter
        filtered_frame = apply_filter(frame, current_filter)
        
        # Display filter name on screen
        cv2.putText(filtered_frame, f"Filter: {current_filter}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if hasattr(main, 'show_save_message') and main.show_save_message > 0:
            cv2.putText(filtered_frame, "Image Saved!", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            main.show_save_message -= 1
        
        # Display instructions
        cv2.putText(filtered_frame, "Press 1-8 for filters, 0 for none", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(filtered_frame, "S: Save image, Q: Quit", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show the frame
        cv2.imshow('Camera Filters', filtered_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('0'):
            current_filter = "none"
        elif key == ord('1'):
            current_filter = "dog_ears"
        elif key == ord('2'):
            current_filter = "glasses"
        elif key == ord('3'):
            current_filter = "mustache"
        elif key == ord('4'):
            current_filter = "crown"
        elif key == ord('5'):
            current_filter = "cartoon"
        elif key == ord('6'):
            current_filter = "red_glow"
        elif key == ord('7'):
            current_filter = "face_blur"
        elif key == ord('8'):
            current_filter = "sketch"
        elif key == ord('s') or key == ord('S'):
            saved_filename = save_image(filtered_frame)
            if saved_filename:
            
                main.show_save_message = 30
                print(f"Image saved as: {saved_filename}")

    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
main.show_save_message=0

if __name__ == "__main__":
    main()