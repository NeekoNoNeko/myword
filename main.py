import pynput
import pyautogui
import easyocr
from PIL import Image
import os
import datetime
import re
import numpy as np
import math
import cv2

# --- Configuration ---
WORD_BOOK_FILE = "wordbook.txt"
SCREENSHOT_SIZE = 100 # Size of the square region around the mouse cursor to capture (e.g., 100 means 100x100 pixels)
VISUALIZE_PROCESS = True # Set to True to show intermediate image processing steps
VISUALIZATION_RESOLUTION = (500, 500) # Fixed resolution for visualization windows (width, height)

# Initialize EasyOCR reader (this might download models the first time)
# You can add more languages, e.g., reader = easyocr.Reader(['en', 'ch_sim'])
reader = easyocr.Reader(['en'])

def _process_image_for_ocr(screenshot_np, screenshot_top, screenshot_left, reader, VISUALIZE_PROCESS):
    """
    Performs image pre-processing and OCR, with optional visualization.
    Returns OCR results, the (potentially) cropped image, and crop_offset_x for coordinate adjustment.
    """
    if VISUALIZE_PROCESS:
        resized_original = cv2.resize(screenshot_np, VISUALIZATION_RESOLUTION)
        cv2.imshow("1. Original Screenshot", cv2.cvtColor(resized_original, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
    
    # Convert to grayscale
    gray_image = cv2.cvtColor(screenshot_np, cv2.COLOR_BGR2GRAY)
    
    # Apply binary thresholding (adjust threshold value if needed)
    _, binary_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    if VISUALIZE_PROCESS:
        resized_binary = cv2.resize(binary_image, VISUALIZATION_RESOLUTION)
        cv2.imshow("2. Binary Image", resized_binary)
        cv2.waitKey(0)
    
    # Calculate horizontal histogram projection (sum along columns)
    horizontal_projection = np.sum(binary_image, axis=0)
    
    # Find left and right boundaries of text
    text_left = -1
    text_right = -1
    
    for i in range(len(horizontal_projection)):
        if horizontal_projection[i] > 0:
            text_left = i
            break
            
    for i in range(len(horizontal_projection) - 1, -1, -1):
        if horizontal_projection[i] > 0:
            text_right = i
            break
            
    cropped_image_np = screenshot_np
    crop_offset_x = 0 # Default offset
    if text_left != -1 and text_right != -1 and text_right > text_left:
        cropped_image_np = screenshot_np[:, text_left:text_right] # Crop columns
        crop_offset_x = text_left
    
    if VISUALIZE_PROCESS:
        resized_cropped = cv2.resize(cropped_image_np, VISUALIZATION_RESOLUTION)
        cv2.imshow("3. Cropped Image (after horizontal projection)", cv2.cvtColor(resized_cropped, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)

    # Perform OCR using EasyOCR on the (potentially) cropped image
    results = reader.readtext(cropped_image_np)
    
    return results, cropped_image_np, crop_offset_x

def get_word_under_mouse():
    mouse_x, mouse_y = pyautogui.position()
    
    # Capture a small region around the mouse cursor
    screenshot_left = mouse_x - SCREENSHOT_SIZE // 2
    screenshot_top = mouse_y - SCREENSHOT_SIZE // 2
    screenshot_region = (screenshot_left, screenshot_top, SCREENSHOT_SIZE, SCREENSHOT_SIZE)
    screenshot = pyautogui.screenshot(region=screenshot_region)
    
    # Convert PIL Image to NumPy array for EasyOCR and OpenCV
    screenshot_np = np.array(screenshot)
    
    # Process image and get OCR results
    results, processed_image_np, crop_offset_x = _process_image_for_ocr(screenshot_np, screenshot_top, screenshot_left, reader, VISUALIZE_PROCESS)
    
    closest_word = ""
    min_distance = float('inf')

    # Mouse position relative to the original 100x100 screenshot
    mouse_x_in_screenshot = mouse_x - screenshot_left
    mouse_y_in_screenshot = mouse_y - screenshot_top

    # Adjust mouse_x_in_screenshot based on horizontal cropping
    adjusted_mouse_x_in_processed_image = mouse_x_in_screenshot - crop_offset_x
    # y-coordinate is not affected by horizontal cropping
    adjusted_mouse_y_in_processed_image = mouse_y_in_screenshot

    # Create a copy of the processed image to draw bounding boxes for visualization
    display_image = processed_image_np.copy()

    for (bbox, text, prob) in results:
        # Draw bounding box on the display image
        if VISUALIZE_PROCESS:
            (top_left, top_right, bottom_right, bottom_left) = bbox
            top_left = tuple(map(int, top_left))
            bottom_right = tuple(map(int, bottom_right))
            cv2.rectangle(display_image, top_left, bottom_right, (0, 255, 0), 2) # Green rectangle
            cv2.putText(display_image, text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        words_in_text = re.findall(r"\b[a-zA-Z\']+\b", text)
        if not words_in_text: 
            continue

        bbox_center_x = (bbox[0][0] + bbox[2][0]) / 2
        bbox_center_y = (bbox[0][1] + bbox[2][1]) / 2

        distance = math.sqrt((adjusted_mouse_x_in_processed_image - bbox_center_x)**2 + (adjusted_mouse_y_in_processed_image - bbox_center_y)**2)

        if distance < min_distance:
            min_distance = distance
            closest_word = words_in_text[0].strip()
    
    if VISUALIZE_PROCESS:
        resized_display = cv2.resize(display_image, VISUALIZATION_RESOLUTION)
        cv2.imshow("4. OCR Results with Bounding Boxes", cv2.cvtColor(resized_display, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return closest_word

def on_press(key):
    try:
        if key == pynput.keyboard.Key.enter:
            print("Enter key pressed. Attempting to capture word...")
            word = get_word_under_mouse()
            if word:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(WORD_BOOK_FILE, "a", encoding="utf-8") as f:
                    f.write(f"{timestamp}: {word}\n")
                print(f"Added to wordbook: {word}")
            else:
                print("No word detected under mouse cursor.")
    except AttributeError:
        pass # Handle special keys

def main():
    print("Word capture tool started. Move your mouse over a word and press Enter to add it to your wordbook.")
    print(f"Words will be saved to {os.path.abspath(WORD_BOOK_FILE)}")
    print("Using EasyOCR for text recognition with image pre-processing (vertical segmentation). First run might download language models.")
    if VISUALIZE_PROCESS:
        print(f"Visualization is ENABLED. Windows will be fixed to {VISUALIZATION_RESOLUTION[0]}x{VISUALIZATION_RESOLUTION[1]} resolution. Press any key to advance through image processing steps.")
    else:
        print("Visualization is DISABLED. Set VISUALIZE_PROCESS = True in main.py to enable.")
    print("Press Ctrl+C to stop the tool.")

    with pynput.keyboard.Listener(on_press=on_press) as listener:
        listener.join()

if __name__ == "__main__":
    main()