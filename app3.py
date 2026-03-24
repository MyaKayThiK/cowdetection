import streamlit as st
import os
import tempfile
import cv2
from ultralytics import YOLO
from PIL import Image

# Load your trained YOLOv8 model
model = YOLO(r'C:\Users\User\Desktop\project\maynaugument.pt')

# Title
st.title("🐄 Cow Detection System")

# File uploader (image or video)
uploaded_file = st.file_uploader("Upload Image or Video", type=["jpg", "jpeg", "png", "mp4"])

if uploaded_file:
    # Save to a temp file
    suffix = uploaded_file.name.split('.')[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix='.' + suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Show the uploaded file (left)
    st.subheader("📥 Uploaded")
    if suffix in ["jpg", "jpeg", "png"]:
        st.image(tmp_path, caption="Uploaded Image", use_column_width=True)
    elif suffix == "mp4":
        st.video(tmp_path)

    # Detect button
    if st.button("🔍 Detect"):
        st.subheader("✅ Detection Result")
        
        # Run YOLOv8 on the uploaded file
        results = model.predict(source=tmp_path, save=True, conf=0.4)

        # Get result path
        result_dir = results[0].save_dir
        result_files = os.listdir(result_dir)
        result_file = next((f for f in result_files if f.endswith((".jpg", ".png", ".mp4"))), None)
        result_path = os.path.join(result_dir, result_file)

        # Show the result (right)
        if result_path.endswith(".mp4"):
            st.video(result_path)
        else:
            st.image(result_path, caption="Detected Result", use_column_width=True)
