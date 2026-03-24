from flask import Flask, render_template, request
import os
import shutil
import cv2
import subprocess
from ultralytics import YOLO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# Load YOLOv8 model
model = YOLO(r'C:\Users\User\Desktop\project\best (9).pt')

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

def resize_video(input_path, output_path, width=640):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
        ffmpeg_path,
        '-y',
        '-i', input_path,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        output_path
    ]
    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['file']
    filename = file.filename
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov'))

    if is_video:
        resized_path = os.path.join(app.config['UPLOAD_FOLDER'], 'resized_' + filename)
        resize_video(input_path, resized_path, width=640)
        source_path = resized_path
    else:
        source_path = input_path

    # Run YOLO detection
    results = model.predict(
        source=source_path,
        save=True,
        save_txt=False,
        conf=0.25,
        iou=0.4,
        retina_masks=False,
        stream=False
    )

    save_dir = results[0].save_dir
    print(f"[DEBUG] YOLO result saved in: {save_dir}")
    files = os.listdir(save_dir)
    print(f"[DEBUG] Contents of save_dir: {files}")

    video_files = [f for f in files if f.endswith('.avi')]
    image_files = [f for f in files if f.lower().endswith(('.jpg', '.png'))]

    result_files = []

    # Convert videos to mp4
    for avi in video_files:
        avi_path = os.path.join(save_dir, avi)
        mp4_filename = os.path.splitext(avi)[0] + '.mp4'
        result_dst_path = os.path.join(app.config['RESULT_FOLDER'], mp4_filename)
        convert_to_mp4_ffmpeg(avi_path, result_dst_path)
        result_files.append(mp4_filename)
        print(f"[INFO] Converted and copied {avi} -> {mp4_filename}")

    # Copy all images
    for img in image_files:
        src = os.path.join(save_dir, img)
        dst = os.path.join(app.config['RESULT_FOLDER'], img)
        shutil.copy(src, dst)
        result_files.append(img)

    if not result_files:
        return render_template('index.html', error="Detection completed, but no usable output was found.")

    # Normalize slashes for web
    result_files = [f.replace('\\', '/') for f in result_files]

    return render_template(
        'index.html',
        result_files=result_files,
        uploaded_file=filename
    )

if __name__ == '__main__':
    app.run(debug=True)
