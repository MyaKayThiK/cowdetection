from flask import Flask, render_template, request, redirect, url_for
import os
from ultralytics import YOLO
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
RESULT_NAME = 'result'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

model = YOLO(r"C:\Users\User\Desktop\project\best (9).pt")  # Your trained model

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_FOLDER, RESULT_NAME), exist_ok=True)

uploaded_file_path = None  # To store uploaded file path

@app.route('/', methods=['GET', 'POST'])
def index():
    global uploaded_file_path
    output_path = None

    if request.method == 'POST':
        if 'upload' in request.form:
            file = request.files['file']
            filename = f"{uuid.uuid4().hex}_{file.filename}"
            uploaded_file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(uploaded_file_path)
        
        elif 'detect' in request.form and uploaded_file_path:
            # Run detection
            results = model.predict(source=uploaded_file_path, save=True,
                                    project=OUTPUT_FOLDER, name=RESULT_NAME, exist_ok=True)
            
            result_files = os.listdir(os.path.join(OUTPUT_FOLDER, RESULT_NAME))
            result_files = [f for f in result_files if f.endswith(('.jpg', '.png', '.mp4'))]
            if result_files:
                output_path = os.path.join('outputs', RESULT_NAME, result_files[0])

    preview_path = uploaded_file_path if uploaded_file_path else None
    return render_template('indexadd.html',
                           preview_path=preview_path,
                           output_path=output_path)

if __name__ == '__main__':
    app.run(debug=True)
