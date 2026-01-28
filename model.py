import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Folder where dataset is stored
data_dir = 'dataset'

# Arrays to store the feature vectors and labels
X = []
y = []

# To store class descriptions
class_descriptions = {}

# Resize all images to a fixed size
img_size = (100, 100)

# Go through each class folder
for label in os.listdir(data_dir):
    class_folder = os.path.join(data_dir, label)
    
    if not os.path.isdir(class_folder):
        continue  # skip files that are not folders

    # Load class description from optional description.txt file
    desc_file = os.path.join(class_folder, "description.txt")
    if os.path.exists(desc_file):
        with open(desc_file, "r", encoding="utf-8") as f:
            description = f.read().strip()
    else:
        description = f"No description available for {label}"
    
    # Store in dictionary
    class_descriptions[label] = description

    # Go through the images in the class folder
    for file in os.listdir(class_folder):
        img_path = os.path.join(class_folder, file)
        
        # Skip the description file
        if file.lower().endswith(".txt"):
            continue
        
        # Load the image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Warning: Failed to load {img_path}")
            continue

        # Resize the image
        img = cv2.resize(img, img_size)

        # Flatten into a feature vector
        features = img.flatten()

        # Store features and label
        X.append(features)
        y.append(label)

# Convert lists to numpy arrays
X = np.array(X)
y = np.array(y)

# Create and train KNN model (1-NN)
model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)

# Save model and descriptions
joblib.dump(model, "knn_model.pkl")
joblib.dump(class_descriptions, "class_descriptions.pkl")

print("✅ Model training completed")
print("Total samples:", len(X))
print("Labels:", np.unique(y))
print("Descriptions saved for each class!")

