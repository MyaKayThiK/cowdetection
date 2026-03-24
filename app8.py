from flask import Flask, render_template, request, redirect, url_for
import os
import shutil
import cv2
import subprocess
from ultralytics import YOLO
from werkzeug.utils import secure_filename

# Example color: red in BGR
BBOX_COLOR = (0, 255, 0)
BBOX_THICKNESS = 3

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

model = YOLO(r'C:\Users\User\Desktop\project\best (12).pt')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

def resize_video(input_path, output_path, width=640):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if original_width == 0 or original_height == 0:
        cap.release()
        raise RuntimeError(f"Failed to read video size from {input_path}")
    height = int(original_height * (width / original_width))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        resized = cv2.resize(frame, (width, height))
        out.write(resized)

    cap.release()
    out.release()

def convert_to_mp4_ffmpeg(input_path, output_path):
    ffmpeg_path = r'C:\Users\User\Desktop\project\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe'
    command = [
        ffmpeg_path, '-y',
        '-i', input_path,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        output_path
    ]
    res = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print("[ERROR] FFmpeg failed:")
        print(res.stderr.decode(errors='ignore'))


@app.route('/')
def home():
    return render_template('home1.html')

@app.route('/detection')
def detection_page():
    return render_template('index6.html')


@app.route('/detect', methods=['POST'])
def detect():
    for f in os.listdir(app.config['RESULT_FOLDER']):
        fp = os.path.join(app.config['RESULT_FOLDER'], f)
        if os.path.isfile(fp):
            os.remove(fp)

    file = request.files['file']
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov'))
    if is_video:
        resized_name = 'resized_' + filename
        resized_path = os.path.join(app.config['UPLOAD_FOLDER'], resized_name)
        resize_video(input_path, resized_path, width=640)
        source_path = resized_path
    else:
        source_path = input_path

    results = model.predict(source=source_path, save=True, conf=0.25, iou=0.4)
    # Loop through results and change bbox color
    for r in results:
        img = r.orig_img.copy()  # get original image/frame
        if hasattr(r, 'boxes') and len(r.boxes) > 0:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)
        # Overwrite result image
        r.orig_img = img
    save_dir = results[0].save_dir
    files = os.listdir(save_dir)

    expected_base = os.path.splitext(os.path.basename(source_path))[0]
    chosen_file = None
    result_type = None

    if is_video:
        for ext in ('.avi', '.mp4'):
            if expected_base + ext in files:
                chosen_file = expected_base + ext
                result_type = 'video'
                break
    else:
        for ext in ('.jpg', '.png', '.jpeg'):
            if expected_base + ext in files:
                chosen_file = expected_base + ext
                result_type = 'image'
                break

    if not chosen_file:
        return render_template('index6.html', error="No output found.", uploaded_file=filename)

    src_path = os.path.join(save_dir, chosen_file)
    if result_type == 'video':
        if chosen_file.endswith('.avi'):
            mp4_name = os.path.splitext(chosen_file)[0] + '.mp4'
            dst_path = os.path.join(app.config['RESULT_FOLDER'], mp4_name)
            convert_to_mp4_ffmpeg(src_path, dst_path)
            final_name = mp4_name
        else:
            dst_path = os.path.join(app.config['RESULT_FOLDER'], chosen_file)
            shutil.copy(src_path, dst_path)
            final_name = chosen_file
    else:
        dst_path = os.path.join(app.config['RESULT_FOLDER'], chosen_file)
        shutil.copy(src_path, dst_path)
        final_name = chosen_file

    final_name = final_name.replace('\\', '/')

    return render_template('index6.html',
                           result_file=final_name,
                           result_type=result_type,
                           uploaded_file=filename)
@app.route('/information')
def information_page():
    return render_template("description.html")

@app.route('/dataset')
def dataset_page():
    return render_template("dataset.html")

@app.route('/analysis')
def analysis_page():
    return render_template("insights.html")

@app.route('/about')
def about_page():
    return render_template("about.html")

if __name__ == '__main__':
    app.run(debug=True)
