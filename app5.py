from flask import Flask, render_template, request
import os
import shutil
import cv2
import subprocess
from ultralytics import YOLO
from werkzeug.utils import secure_filename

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
    if not fps or fps <= 1:
        fps = 25  # fallback to a sane fps if probe failed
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
    # Make sure this path points to your ffmpeg.exe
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
    res = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print("[ERROR] FFmpeg failed:")
        print(res.stderr.decode(errors='ignore'))

@app.route('/', methods=['GET'])
def index():
    return render_template('index5.html')

@app.route('/detect', methods=['POST'])
def detect():
    # 1) Clear previous results so only the latest output shows
    for f in os.listdir(app.config['RESULT_FOLDER']):
        fp = os.path.join(app.config['RESULT_FOLDER'], f)
        if os.path.isfile(fp):
            os.remove(fp)

    # 2) Save upload
    file = request.files['file']
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    # 3) Decide if image or video
    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov'))

    # 4) For video we resize to keep inference lighter (and to have a predictable base name)
    if is_video:
        resized_name = 'resized_' + filename  # e.g., resized_v14.mp4
        resized_path = os.path.join(app.config['UPLOAD_FOLDER'], resized_name)
        resize_video(input_path, resized_path, width=640)
        source_path = resized_path
    else:
        source_path = input_path

    # 5) Run YOLO detection and save outputs
    results = model.predict(
        source=source_path,
        save=True,
        save_txt=False,
        conf=0.25,
        iou=0.4,
        retina_masks=False,
        stream=False
    )

    # 6) Inspect YOLO's output folder for THIS run
    save_dir = results[0].save_dir  # e.g., runs/detect/predictXX
    files = os.listdir(save_dir)
    print(f"[DEBUG] YOLO result saved in: {save_dir}")
    print(f"[DEBUG] Contents of save_dir: {files}")

    # 7) Determine expected output name for just the current file
    #    YOLO saves annotated file using the source basename
    expected_base = os.path.splitext(os.path.basename(source_path))[0]  # for image: img19 ; for video: resized_v14
    print(f"[DEBUG] expected_base for this run: {expected_base}")

    chosen_file = None
    result_type = None

    if is_video:
        # Prefer a video output that matches the resized basename
        # YOLO typically writes AVI; accept MP4 too in case it's already mp4
        preferred_video_exts = ('.avi', '.mp4')
        for ext in preferred_video_exts:
            candidate = expected_base + ext
            if candidate in files:
                chosen_file = candidate
                result_type = 'video'
                break

        # Fallback: choose the newest video in this folder if exact name not found
        if not chosen_file:
            videos = [f for f in files if f.lower().endswith(preferred_video_exts)]
            if videos:
                videos.sort(key=lambda f: os.path.getmtime(os.path.join(save_dir, f)), reverse=True)
                chosen_file = videos[0]
                result_type = 'video'
    else:
        # Image case: look for exactly the same basename with .jpg or .png
        for ext in ('.jpg', '.png', '.jpeg'):
            candidate = expected_base + ext
            if candidate in files:
                chosen_file = candidate
                result_type = 'image'
                break

        # Fallback: choose the newest image if exact not found
        if not chosen_file:
            images = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if images:
                images.sort(key=lambda f: os.path.getmtime(os.path.join(save_dir, f)), reverse=True)
                chosen_file = images[0]
                result_type = 'image'

    if not chosen_file:
        return render_template('index5.html', error="Detection ran, but no output for this file was found.", uploaded_file=filename)

    print(f"[INFO] Chosen output for this upload: {chosen_file}")

    # 8) Copy/convert ONLY the chosen file into static/results
    src_path = os.path.join(save_dir, chosen_file)

    if result_type == 'video':
        # Convert AVI -> MP4 if needed
        if chosen_file.lower().endswith('.avi'):
            mp4_name = os.path.splitext(chosen_file)[0] + '.mp4'
            dst_path = os.path.join(app.config['RESULT_FOLDER'], mp4_name)
            convert_to_mp4_ffmpeg(src_path, dst_path)
            final_name = mp4_name
        else:
            # Already mp4
            dst_path = os.path.join(app.config['RESULT_FOLDER'], chosen_file)
            shutil.copy(src_path, dst_path)
            final_name = chosen_file
    else:
        # Image
        dst_path = os.path.join(app.config['RESULT_FOLDER'], chosen_file)
        shutil.copy(src_path, dst_path)
        final_name = chosen_file

    print(f"[INFO] ✅ Copied result to: {dst_path}")

    # 9) Normalize for web paths
    final_name = final_name.replace('\\', '/')

    # 10) Render single result for this upload only
    return render_template(
        'index5.html',
        result_file=final_name,
        result_type=result_type,
        uploaded_file=filename
    )

if __name__ == '__main__':
    # Disable auto-reloader noise if you’d like:
    # app.run(debug=True, use_reloader=False)
    app.run(debug=True)
