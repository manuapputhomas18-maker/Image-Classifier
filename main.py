import cv2
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

# Load Cat Images
for img in os.listdir("dataset/cats"):
    path = os.path.join("dataset/cats", img)

    image = cv2.imread(path)
    image = cv2.resize(image, (64, 64))

    data.append(image.flatten())
    labels.append(0)

# Load Dog Images
for img in os.listdir("dataset/dogs"):
    path = os.path.join("dataset/dogs", img)

    image = cv2.imread(path)
    image = cv2.resize(image, (64, 64))

    data.append(image.flatten())
    labels.append(1)

X = np.array(data)
y = np.array(labels)

print("Images Loaded:", len(X))

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = SVC(kernel='rbf')

model.fit(X_train, y_train)

print("Model Trained Successfully")

# Prediction
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy * 100)

# ==========================
# TEST NEW IMAGE
# ==========================
import os

print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

test_img = cv2.imread("test.jpg")

if test_img is None:
    print("Error: test.jpg not found")
else:
    test_img = cv2.resize(test_img, (64, 64))
    test_img = test_img.flatten().reshape(1, -1)

    result = model.predict(test_img)

    if result[0] == 0:
        print("Prediction: Cat")
    else:
        print("Prediction: Dog")