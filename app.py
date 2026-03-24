# # app.py
# from flask import Flask, render_template, request, send_file
# from ultralytics import YOLO
# import os
# import cv2
# from werkzeug.utils import secure_filename
# import uuid

# app = Flask(__name__)
# UPLOAD_FOLDER = 'static/uploads'
# OUTPUT_FOLDER = 'static/outputs'
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# model = YOLO(r'C:\Users\User\Desktop\project\maynaugument.pt')  # Replace with your trained model path


# def detect_on_image(image_path):
#     results = model(image_path)[0]
#     result_image = results.plot()
#     output_path = os.path.join(OUTPUT_FOLDER, f"det_{uuid.uuid4()}.jpg")
#     cv2.imwrite(output_path, result_image)
#     return output_path


# def detect_on_video(video_path):
#     cap = cv2.VideoCapture(video_path)
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     out_path = os.path.join(OUTPUT_FOLDER, f"det_{uuid.uuid4()}.mp4")
#     out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         results = model(frame)[0]
#         result_frame = results.plot()
#         out.write(result_frame)

#     cap.release()
#     out.release()
#     return out_path


# @app.route('/', methods=['GET', 'POST'])
# def index():
#     input_path = None
#     output_path = None
#     if request.method == 'POST':
#         file = request.files['file']
#         if file:
#             filename = secure_filename(file.filename)
#             input_path = os.path.join(UPLOAD_FOLDER, filename)
#             file.save(input_path)
#             ext = os.path.splitext(filename)[1].lower()
#             if ext in ['.jpg', '.jpeg', '.png']:
#                 output_path = detect_on_image(input_path)
#             elif ext in ['.mp4', '.avi', '.mov']:
#                 output_path = detect_on_video(input_path)
#     return render_template('index.html', input_path=input_path, output_path=output_path)


# if __name__ == '__main__':
#     app.run(debug=True)



from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2
from werkzeug.utils import secure_filename
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load your trained model
model = YOLO(r'C:\Users\User\Desktop\project\maynaugument.pt')  # Replace with your trained model path


def detect_on_image(image_path):
    results = model(image_path)[0]
    result_image = results.plot()
    output_path = os.path.join(OUTPUT_FOLDER, f"det_{uuid.uuid4()}.jpg")
    cv2.imwrite(output_path, result_image)
    return output_path


def detect_on_video(video_path):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 25  # fallback

    out_path = os.path.join(OUTPUT_FOLDER, f"det_{uuid.uuid4()}.mp4")
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 3 != 0:
            out.write(frame)
            continue

        results = model(frame)[0]
        result_frame = results.plot()
        result_frame = cv2.cvtColor(result_frame, cv2.COLOR_RGB2BGR)  # 🔥 Convert to BGR

        if result_frame.shape[1] != width or result_frame.shape[0] != height:
            result_frame = cv2.resize(result_frame, (width, height))

        out.write(result_frame)

    cap.release()
    out.release()
    return out_path




@app.route('/', methods=['GET', 'POST'])
def index():
    input_path = None
    output_path = None
    error = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            input_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(input_path)

            ext = os.path.splitext(filename)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png']:
                output_path = detect_on_image(input_path)
            elif ext in ['.mp4', '.avi', '.mov']:
                output_path = detect_on_video(input_path)

            if output_path is None:
                error = "Detection failed or no frames detected."

    return render_template('index.html', input_path=input_path, output_path=output_path, error=error)


if __name__ == '__main__':
    app.run(debug=True)