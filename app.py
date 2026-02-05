from flask import Flask, render_template, request
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)

model = load_model("sugarcane_model.h5")
classes = ['Healthy', 'Mosaic', 'RedRot', 'Rust', 'Yellow']

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_path = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            image_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(image_path)

            img = cv2.imread(image_path)
            img = cv2.resize(img, (128,128))
            img = img / 255.0
            img = np.reshape(img, (1,128,128,3))

            result = model.predict(img)
            prediction = classes[np.argmax(result)]

    return render_template('index.html',
                           prediction=prediction,
                           image=image_path)

if __name__ == '__main__':
    app.run(debug=True)
