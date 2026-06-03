import os
import cv2
import numpy as np
import heapq

# Get the directory of the current Python file
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the image file
image_path = os.path.join(script_dir, "maze_1.jpg") # Assuming this is your maze image

# Load image safely
img = cv2.imread(image_path)

if img is None:
    raise Exception(f"Could not load image at path: {image_path}")

# Resize image for faster processing and consistency
max_size = 800
h, w = img.shape[:2]
scale = min(max_size / w, max_size / h)
if scale < 1: # Only resize if image is larger than max_size
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

# Store original image for drawing the path
display_img = img.copy()

# --- Define color ranges using HSV for better robustness ---
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Green (Start) - Adjust these values based on your specific green shade
# H: 30-90 (ish), S: 50-255, V: 50-255
lower_green = np.array([30, 50, 50])
upper_green = np.array([90, 255, 255])
green_mask = cv2.inRange(hsv, lower_green, upper_green)

# Red (Goal) - Adjust these values based on your specific red shade
# Red has a hue range at both ends of the spectrum (0-10 and 170-180)
# We'll check for both parts
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([179, 255, 255])
red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
red_mask = cv2.bitwise_or(red_mask1, red_mask2)


# --- Locate Start (Green) and Goal (Red) using masks ---
start_points = np.argwhere(green_mask > 0)
goal_points = np.argwhere(red_mask > 0)

start, goal = None, None
if len(start_points) > 0:
    # Take the average or simply the first detected point for start
    start = (start_points[0][1], start_points[0][0]) # (x, y)
    # You might want to refine this to find the *center* of the green blob
else:
    print("Warning: Green start point not found using HSV mask.")

if len(goal_points) > 0:
    # Take the average or simply the first detected point for goal
    goal = (goal_points[0][1], goal_points[0][0]) # (x, y)
    # You might want to refine this to find the *center* of the red blob
else:
    print("Warning: Red goal point not found using HSV mask.")

if not start or not goal:
    raise ValueError("Start or Goal not found in image after HSV masking!")

print(f"Detected Start: {start}, Goal: {goal}")

# --- Prepare map: identify walls ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# A more robust way to define free path: thresholding for light areas
# And then apply morphological operations to clean up
_, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY) # Adjust threshold if needed
# Optionally, apply morphological opening to remove small noise or thin walls
kernel = np.ones((3,3),np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

free = (thresh > 0) # True for path, False for wall

# Ensure start and goal points are considered free
free[start[1], start[0]] = True
free[goal[1], goal[0]] = True

# --- Dijkstra Algorithm ---
h, w = gray.shape
dist = np.full((h, w), np.inf)
prev = np.full((h, w, 2), -1, dtype=int)
pq = []

sx, sy = start
gx, gy = goal
dist[sy, sx] = 0
heapq.heappush(pq, (0, (sx, sy)))

dirs = [(-1,0), (1,0), (0,-1), (0,1)]  # 4-directional

while pq:
    d, (x, y) = heapq.heappop(pq)

    # Check if we reached the goal (or one of the goal pixels if it's a blob)
    if (x, y) == (gx, gy):
        break # Found the shortest path to *a* goal pixel

    if d > dist[y, x]:
        continue

    for dx, dy in dirs:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h and free[ny, nx]:
            nd = d + 1
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                prev[ny, nx] = [x, y]
                heapq.heappush(pq, (nd, (nx, ny)))

# --- Reconstruct path ---
path = []
x, y = gx, gy
while (x, y) != (-1, -1) and (x, y) != (sx, sy):
    path.append((x, y))
    x, y = prev[y, x]
path.append((sx, sy))
path = path[::-1]

if len(path) <= 1: # Path only contains start point or nothing
    print("No path found!")
else:
    # --- Draw path ---
    for i in range(1, len(path)):
        cv2.line(display_img, path[i-1], path[i], (0, 0, 255), 1) # Red line for path

    cv2.imshow("Dijkstra Path", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
