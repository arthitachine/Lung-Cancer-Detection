from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

MODEL_PATH = 'final_model.keras'
model = load_model(MODEL_PATH)

# Replace with your actual class folder names as keys, numbers as values
CLASS_INDICES = {
    'colon_aca': 0,
    'colon_n': 1,
    'lung_aca': 2,
    'lung_n': 3,
    'lung_scc': 4,
    'normal': 5,
    'pneumonia': 6
}
# Inverse mapping from index to class label
INDICES_TO_CLASS = {v: k for k, v in CLASS_INDICES.items()}
LABEL_MAP = {
    'colon_aca': 'Colon Cancer (Adenocarcinoma)',
    'colon_n': 'Colon Normal',
    'lung_aca': 'Lung Cancer (Adenocarcinoma)',
    'lung_n': 'Lung Normal',
    'lung_scc': 'Lung Cancer (Squamous)',
    'normal': 'No Pneumonia',
    'pneumonia': 'Pneumonia Detected'
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocess image
    img = image.load_img(filepath, target_size=(224, 224))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)
    pred_class_index = np.argmax(preds)
    raw_label = INDICES_TO_CLASS.get(pred_class_index, "Unknown")
    pred_class_label = LABEL_MAP.get(raw_label, raw_label)
    os.remove(filepath)  # Clean up

    return jsonify({'predicted_class': pred_class_label, 'scores': preds.tolist()})

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)
