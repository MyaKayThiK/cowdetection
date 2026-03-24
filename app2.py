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
    ffmpeg_path = r'C:\Users\User\Desktop\project\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe'  # <-- Update this to your actual path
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
    return render_template('index2.html')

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
    image_files = [f for f in files if f.endswith(('.jpg', '.png'))]

    converted_files = []

    for avi in video_files:
            avi_path = os.path.join(save_dir, avi)
            mp4_filename = os.path.splitext(avi)[0] + '.mp4'
            result_dst_path = os.path.join(app.config['RESULT_FOLDER'], mp4_filename)
            convert_to_mp4_ffmpeg(avi_path, result_dst_path)
            converted_files.append(mp4_filename)
            print(f"[INFO]  Converted and copied {avi} -> {mp4_filename}")

        # Fall back to image if no video files
    if not converted_files and image_files:
            image_file = image_files[0]
            src = os.path.join(save_dir, image_file)
            dst = os.path.join(app.config['RESULT_FOLDER'], image_file)
            shutil.copy(src, dst)
            result_file = image_file
            result_type = 'image'
    else:
            result_file = converted_files[0] if converted_files else None
            result_type = 'video' if result_file else None

    if not result_file:
            return render_template('index.html', error=" Detection completed, but no usable output was found.")

    result_file = result_file.replace('\\', '/')
 # Ensure forward slashes for browser
    result_type = 'video' if result_file.endswith('.mp4') else 'image'

    return render_template(
        'index2.html',
        result_file=result_file,
        result_type=result_type,
        uploaded_file=filename
    )

if __name__ == '__main__':
    app.run(debug=True)
