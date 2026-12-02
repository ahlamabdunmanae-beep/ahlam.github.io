#นางสาวอะห์ลาม อับดุลมาแน

import cv2
import numpy as np

# Load the image and resize it to a fixed size
image = cv2.imread('1.png')
image = cv2.resize(image, (300, 300))

# Convert the image from BGR color space to Grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Otsu's Thresholding (using THRESH_BINARY_INV to make objects white and background black)
threshold_value, thresh_image = cv2.threshold(
    gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

print(f"Otsu's Calculated Threshold Value: {threshold_value}")

# Perform Connected Component Labeling to analyze and count objects
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    thresh_image, 8, cv2.CV_32S
)

pill_count = 0

# Loop through all detected labels (start from index 1 to skip background)
for i in range(1, num_labels):
    area = stats[i, cv2.CC_STAT_AREA]

    # Filter out small noise artifacts based on area threshold
    if area > 30:
        pill_count += 1

        # Extract bounding box coordinates
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        # Draw green bounding box and overlay sequence number in red
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            image, str(pill_count), (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1
        )

print(f"Total pills counted: {pill_count}")

# Display results in windows
cv2.imshow('Final Result', image)
cv2.imshow("Otsu's Thresholding (Mask)", thresh_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
