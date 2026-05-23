# ==============================
# Facial Emotion Recognition
# Training Script
# ==============================

# Install libraries (only for Colab)
# !pip install tensorflow opencv-python matplotlib

import zipfile
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ======================================
# STEP 1: Extract Dataset
# ======================================

os.makedirs("/content/data/train", exist_ok=True)
os.makedirs("/content/data/test", exist_ok=True)

with zipfile.ZipFile("train.zip", 'r') as zip_ref:
    zip_ref.extractall("/content/data/train")

with zipfile.ZipFile("test.zip", 'r') as zip_ref:
    zip_ref.extractall("/content/data/test")

print("Dataset Extracted Successfully!")

# ======================================
# STEP 2: Dataset Paths
# ======================================

train_path = "/content/data/train/train"
test_path = "/content/data/test/test"

print("Train folders:", os.listdir(train_path))
print("Test folders:", os.listdir(test_path))

# ======================================
# STEP 3: Load Dataset
# ======================================

def load_data_from_folder(data_dir, label_map=None):

    categories = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if label_map is None:
        label_map = {label: idx for idx, label in enumerate(categories)}

    data = []
    labels = []

    for label in categories:

        folder_path = os.path.join(data_dir, label)

        for img_name in os.listdir(folder_path):

            img_path = os.path.join(folder_path, img_name)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (48, 48))

                data.append(img)
                labels.append(label_map[label])

            except:
                continue

    data = np.array(data).reshape(-1, 48, 48, 1) / 255.0
    labels = np.array(labels)

    labels = to_categorical(labels, num_classes=len(label_map))

    return data, labels, label_map

trainX, trainY, label_map = load_data_from_folder(train_path)
testX, testY, _ = load_data_from_folder(test_path, label_map)

print("Label Map:", label_map)
print("Train Shape:", trainX.shape)
print("Test Shape:", testX.shape)

# ======================================
# STEP 4: Build CNN Model
# ======================================

num_classes = len(label_map)

model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)))
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(num_classes, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ======================================
# STEP 5: Train Model
# ======================================

history = model.fit(
    trainX,
    trainY,
    epochs=15,
    batch_size=64,
    validation_data=(testX, testY)
)

# ======================================
# STEP 6: Evaluate Model
# ======================================

loss, acc = model.evaluate(testX, testY)

print(f"Test Accuracy: {acc * 100:.2f}%")

# ======================================
# STEP 7: Plot Accuracy Graph
# ======================================

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# ======================================
# STEP 8: Save Model
# ======================================

model.save("emotion_model.h5")

print("Model Saved Successfully!")