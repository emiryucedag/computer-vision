import os

import cv2
import numpy as np
import matplotlib.pyplot as plt


#reading the image
image_path = "images/sample.jpg"
image = cv2.imread(image_path)
if image is None:
    print(f"Error: Unable to load image from {image_path}")


#imageing the image
cv2.imshow("Original Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()


#image scale
height, width, channels = image.shape
print(f"Image dimensions: {width}x{height}, Channels: {channels}")

#reshaping the image
resized_image = cv2.resize(image, (640, 360))
print(f"Resized Image dimensions: {resized_image.shape[1]}x{resized_image.shape[0]}")

#crop 
resized_height, resized_width = resized_image.shape[:2]
x1, y1 = int(resized_width * 0.2), int(resized_height * 0.2)
x2, y2 = int(resized_width * 0.8), int(resized_height * 0.8)
resized_cropped_image = resized_image[y1:y2, x1:x2] 
cv2.imshow("Cropped Image", resized_cropped_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

#bgr to rgb
rgb_image=cv2.cvtColor(resized_cropped_image, cv2.COLOR_BGR2RGB)
plt.imshow(rgb_image)
plt.show()

#bgr to gray
gray_image = cv2.cvtColor(resized_cropped_image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray_image, cmap='gray')
plt.show()

#normalization (0-255 to 0-1)
normalized_image = resized_cropped_image.astype(np.float32) / 255.0
print(normalized_image.min(), normalized_image.max())

#blur/filtering
blurred_image = cv2.GaussianBlur(normalized_image, (15, 15), 0)
cv2.imshow("Blurred Image", blurred_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

#saving outputs 
cv2.imwrite("outputs/resized_cropped_image.jpg", resized_cropped_image)
cv2.imwrite("outputs/rgb_image.jpg", rgb_image)
cv2.imwrite("outputs/gray_image.jpg", gray_image)
cv2.imwrite("outputs/normalized_image.jpg", normalized_image)
cv2.imwrite("outputs/blurred_image.jpg", blurred_image)