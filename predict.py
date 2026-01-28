import cv2
import joblib
import numpy as np
import os
# Load the trained KNN model
model = joblib.load("knn_model.pkl")
# Load the class descriptions
class_descriptions = joblib.load("class_descriptions.pkl")
# Path to the test image
test_image_path = "orange peels.jpeg"  # Ensure the filename is correct
if not os.path.exists(test_image_path):
    raise FileNotFoundError(f"Test image '{test_image_path}' not found!")
# Load the test image in grayscale
img = cv2.imread(test_image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise ValueError(f"Failed to load image from {test_image_path}")
# Resize to match training size
img = cv2.resize(img, (100, 100))
# Flatten and reshape for prediction
img_flat = img.flatten().reshape(1, -1)
# Make prediction
prediction = model.predict(img_flat)[0]
#random
# Output results
print("Predicted Label:", prediction)
print("Description:", class_descriptions.get(prediction, "No description available"))

