import cv2
import numpy as np
from tensorflow.keras.models import load_model

classes = ['Healthy', 'Mosaic', 'RedRot', 'Rust', 'Yellow']

model = load_model("sugarcane_model.h5")

img = cv2.imread("test_leaf.jpg")
img = cv2.resize(img, (128,128))
img = img / 255.0
img = np.reshape(img, (1,128,128,3))

prediction = model.predict(img)
class_index = np.argmax(prediction)

print("🌱 Disease Detected:", classes[class_index])
 