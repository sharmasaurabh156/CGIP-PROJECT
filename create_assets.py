import cv2
import numpy as np
import os

# Create assets directory if it doesn't exist
if not os.path.exists('assets'):
    os.makedirs('assets')

# Create simple placeholder images
def create_placeholder(name, size, color, text):
    img = np.ones((size[1], size[0], 4), dtype=np.uint8) * color
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0, 255), 2)
    cv2.imwrite(f'assets/{name}.png', img)

# Create placeholders
create_placeholder('dog_ears', (200, 100), (255, 200, 200, 255), 'Dog Ears')
create_placeholder('glasses', (200, 100), (200, 200, 255, 255), 'Glasses')
create_placeholder('mustache', (200, 100), (200, 255, 200, 255), 'Mustache')
create_placeholder('crown', (200, 100), (255, 255, 200, 255), 'Crown')

print("Placeholder assets created!")