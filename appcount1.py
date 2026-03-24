from flask import Flask, render_template, request
import os
import shutil
import cv2
import subprocess
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from deep_sort_realtime.deepsort_tracker import DeepSort

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# Load YOLO model (replace path with your model file)
model = YOLO(r'C:\Users\User\Desktop\project\best (9).pt')

# Create folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)


# ---------------- Helper Functions ----------------
def resize_video(input_path, output_path, width=640, height=640):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25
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


def resize_image(input_path, output_path, width=640, height=640):
    img = cv2.imread(input_path)
    resized = cv2.resize(img, (width, height))
    cv2.imwrite(output_path, resized)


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


def count_unique_cows_in_video(video_path):
    tracker = DeepSort(max_age=30)
    seen_ids = set()

    cap = cv2.VideoCapture(video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection on frame
        results = model.predict(frame, conf=0.25, iou=0.4, imgsz=640, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # cow class
                x1, y1, x2, y2 = box.xyxy[0]
                w, h = x2 - x1, y2 - y1
                conf = float(box.conf[0])
                detections.append(([x1, y1, w, h], conf, 'cow'))

        # Track and assign IDs
        tracks = tracker.update_tracks(detections, frame=frame)
        for track in tracks:
            if track.is_confirmed() and track.class_name == "cow":
                seen_ids.add(track.track_id)

    cap.release()
    return len(seen_ids)


# ---------------- Routes ----------------
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/detection')
def detection_page():
    return render_template('indexcount.html')


@app.route('/detect', methods=['POST'])
def detect():
    # Clear old results
    for f in os.listdir(app.config['RESULT_FOLDER']):
        fp = os.path.join(app.config['RESULT_FOLDER'], f)
        if os.path.isfile(fp):
            os.remove(fp)

    file = request.files['file']
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov'))

    # Resize
    resized_name = 'resized_' + filename
    resized_path = os.path.join(app.config['UPLOAD_FOLDER'], resized_name)
    if is_video:
        resize_video(input_path, resized_path, width=640, height=640)
    else:
        resize_image(input_path, resized_path, width=640, height=640)

    source_path = resized_path

    # Count cows
    if is_video:
        cow_count = count_unique_cows_in_video(source_path)
        results = model.predict(source=source_path, save=True, conf=0.25, iou=0.4, imgsz=640)
    else:
        results = model.predict(source=source_path, save=True, conf=0.25, iou=0.4, imgsz=640)
        cow_count = sum(int(cls) == 0 for cls in results[0].boxes.cls)

    # Save output file
    save_dir = results[0].save_dir
    files = os.listdir(save_dir)
    expected_base = os.path.splitext(os.path.basename(source_path))[0]
    chosen_file, result_type = None, None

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
        return render_template('indexcount.html', error="No output found.", uploaded_file=filename)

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

    return render_template('indexcount.html',
                           result_file=final_name,
                           result_type=result_type,
                           uploaded_file=filename,
                           cow_count=cow_count)


if __name__ == '__main__':
    app.run(debug=True)
