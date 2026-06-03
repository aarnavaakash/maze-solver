import os
import cv2
import numpy as np
import random
import math
import heapq


# Get the directory of the current Python file
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the image file
image_path = os.path.join(script_dir, "maze_5.jpg")

# Load image safely
img = cv2.imread(image_path)

if img is None:
    raise Exception(f"Could not load image at path: {image_path}")


# Scaling of the image < begins >
max_width = 800
max_height = 800
height, width = img.shape[:2]
scaling_factor = min(max_width / width, max_height / height)
if scaling_factor < 1:
    new_size = (int(width * scaling_factor), int(height * scaling_factor))
    image = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
# scaling of the image < ends >
    
    
# marking of color green <begins>
lower_green = np.array([0,100,0])
upper_green = np.array([100,255,100])

lower_black = np.array([0,0,0])
upper_black = np.array([40,40,40])

lower_blue = np.array([100, 0, 0])
upper_blue = np.array([255, 100, 100])

X_start =0
Y_start =0
while(True):
    X_start = random.randint(1, 799)
    Y_start = random.randint(1, 799)
    current_pixel_val = image[Y_start][X_start]
    if np.all(current_pixel_val > lower_green) and np.all(current_pixel_val < upper_green):
        cv2.circle(image, (X_start,Y_start), radius = 5, color = (0,0,255), thickness = -1)
        break   
# marking of color green <ends>


# child growth <phase begins> 

max_length = 60
min_length = 20
max_deviation = 10

i = 0

parent_X = np.empty(0,int)
parent_Y = np.empty(0,int)


parent_X = np.append(parent_X, X_start)
parent_Y = np.append(parent_Y, Y_start)
parent_idx = np.array(0)
        
found = False

X_found = 0
Y_found = 0

while(found==False):
    X_new = random.randint(1, 799)
    Y_new = random.randint(1, 799)
    

    
    # finding closest parent - begins
    min_dist = 1e6
    min_dist_idx = -1
    distances = np.sqrt((X_new-parent_X)**2 + (Y_new-parent_Y)**2)
    min_dist_idx = np.argmin(distances)
    min_dist = distances[min_dist_idx]
    # finding closest parent - end
    
    # closent parents -> cp_X, cp_Y
    cp_X = parent_X[min_dist_idx]
    cp_Y = parent_Y[min_dist_idx]

    current_pixel_val = image[Y_new][X_new]
    dist = math.sqrt((Y_new-cp_Y)**2 + (X_new-cp_X)**2)
    
    if np.all(current_pixel_val>lower_black) and (X_new!=cp_X and abs(X_new-cp_X)>5) and (dist <= max_length and dist >= min_length):
        slope = (Y_new-cp_Y)/(X_new-cp_X)
        # equation of line is --- y=mx+(y_new-m*x_new); slope - m
        start = min(X_new, cp_X)
        end = max(X_new, cp_X)
        flag = True
        for x in range(int(start),int(end+1)):
            y = slope * x + (Y_new - slope * X_new)
            cpv = image[int(y)][x]
            if np.all(cpv<=upper_black):
                flag = False
                break
            # if np.all(cpv >= lower_blue) and np.all(cpv<=upper_blue):
            #     X_found = x
            #     Y_found = y
            #     found = True
        if np.all(current_pixel_val>=lower_blue) and np.all(current_pixel_val<=upper_blue) and flag:
            X_found = X_new
            Y_found = Y_new
            parent_X = np.append(parent_X, X_new)
            parent_Y = np.append(parent_Y, Y_new)
            parent_idx = np.append(parent_idx, min_dist_idx)
            found = True
            
        if(found):
            cv2.line(image, (int(X_found),int(Y_found)), (int(cp_X),int(cp_Y)), color = (0,0,255), thickness=1)
            cv2.circle(image, (int(X_found),int(Y_found)), radius = 5, color = (0,0,255), thickness = -1)
            break
            
        if flag:
            cv2.line(image, (int(X_new),int(Y_new)), (int(cp_X),int(cp_Y)), color = (255,0,255), thickness=1)
            cv2.circle(image, (X_new,Y_new), radius = 1, color = (200,0,255), thickness = -1)

            cv2.imshow('RRT 1',image)
            
            
            parent_X = np.append(parent_X, X_new)
            parent_Y = np.append(parent_Y, Y_new)
            parent_idx = np.append(parent_idx, min_dist_idx)
            
            cv2.waitKey(5)
            i = i+1

        
        
j = len(parent_X)
j = j-1
print(parent_idx)
while(j>0):
    p_idx = parent_idx[j]
    cv2.line(image, (int(parent_X[j]),int(parent_Y[j])), (int(parent_X[p_idx]),int(parent_Y[p_idx])), color = (0,0,255), thickness=3)
    print(p_idx)
    j = p_idx
    
    
#cv2.line(image, (int(X_found),int(Y_new)), (int(parent_X[i]),int(parent_Y[i])), color = (255,0,255), thickness=2)

#print(parent_X,"\n",parent_Y)



# parent growth <phase ends>
cv2.imshow('image',image)

cv2.waitKey(0)
cv2.destroyAllWindows()