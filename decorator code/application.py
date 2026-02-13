import cv2
import math
import numpy as np
import websockets
import asyncio
import json
import os
from helping_functions import overlay_item, smooth_frames, create_buttons, determine_mouse_action


# Correct file paths
image_path = r"C:\Users\Faisal\Desktop\vishesh\decor_item1.png"
item_image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

image_path1 = r"C:\Users\Faisal\Desktop\vishesh\wall1.jpg"
wall_image = cv2.imread(image_path1)

# Check if the images were loaded successfully
if item_image is None:
    
    print(f"Error: Could not load item image from path {image_path}")
    exit()

if wall_image is None:
    print(f"Error: Could not load wall image from path {image_path1}")
    exit()

# Copy original item image for future use
original_item_image = item_image.copy()

# Get the dimensions of the wall image
wall_height, wall_width, _ = wall_image.shape

# Initialize item position variables
item_last_x = (wall_width - item_image.shape[1]) // 2
item_last_y = (wall_height - item_image.shape[0]) // 2

stop = False
stop_mouse = True

# Number of frames to average for smoothing
NUM_FRAMES_TO_SMOOTH = 1

# Lists to store hand landmark positions for smoothing
landmark_positions_x = []
landmark_positions_y = []

# Initialize mouse position variables
last_mouse_x, last_mouse_y = item_last_x, item_last_y

# Calculate the maximum allowed dimensions for the item image
original_width = item_image.shape[1]
original_height = item_image.shape[0]

max_item_width = int(item_image.shape[1] + 50)
max_item_height = int(item_image.shape[0] + 50)
min_item_width = int(item_image.shape[1] - 50)
min_item_height = int(item_image.shape[0] - 50)

# Mouse click event handler
def mouse_click(event, x, y, flags, param):
    global item_image, original_item_image, stop_mouse, item_last_x, item_last_y
    radius, add, sub, reset = param
    
    if event == cv2.EVENT_LBUTTONDOWN:
        item_image, stop_mouse = determine_mouse_action(x, y, item_image, original_item_image, stop_mouse, radius, add, sub, reset, item_last_x, item_last_y)

async def receive_coordinates(websocket, path):
    async for message in websocket:
        coordinates = json.loads(message)
        yield coordinates['x'], coordinates['y']

async def main(websocket, path):
    global item_last_x, item_last_y, landmark_positions_x, landmark_positions_y, NUM_FRAMES_TO_SMOOTH
    async for x, y in receive_coordinates(websocket, path):
        print(x, y)

        # Get a copy of the wall image
        frame = wall_image.copy()

        # Create buttons and get their positions
        frame, radius, add, sub, reset = create_buttons(frame.copy())

        if not stop_mouse:
            smoothed_x, smoothed_y = smooth_frames(x, y, landmark_positions_x, landmark_positions_y, NUM_FRAMES_TO_SMOOTH)
            top_left_x = smoothed_x - item_image.shape[1] // 2
            top_left_y = smoothed_y - item_image.shape[0] // 2

            # Ensure the item does not move beyond the image boundaries
            top_left_x = max(0, min(top_left_x, wall_width - item_image.shape[1]))
            top_left_y = max(0, min(top_left_y, wall_height - item_image.shape[0]))

            item_last_x = top_left_x
            item_last_y = top_left_y

        # If hand not detected, display item at the last detected position
        top_left_x = item_last_x
        top_left_y = item_last_y
        frame = overlay_item(frame, top_left_y, top_left_x, item_image)

        cv2.imshow('Image', frame)

        # Set mouse callback for resizing and moving item
        cv2.setMouseCallback('Image', mouse_click, (radius, add, sub, reset))

        if cv2.waitKey(1) & 0xFF == 27:  # Press 'Esc' to exit
            break

# Run the WebSocket server
if __name__ == "__main__":
    start_server = websockets.serve(main, "localhost", 8765)
    asyncio.get_event_loop().run_until_complete(start_server)
    asyncio.get_event_loop().run_forever()
