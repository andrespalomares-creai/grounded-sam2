import os

import cv2
import streamlit as st

from pipeline import load_models, run_segmentation


st.set_page_config(page_title="Grounded SAM2 Video (CPU)", layout="wide")
st.title("Webcam analyzer (GroundingDINO + SAM2) on CPU")


def models_paths():
    root = os.path.dirname(__file__)
    models_dir = os.path.join(root, "models")
    return (
        os.path.join(models_dir, "GroundingDINO_SwinT_OGC.py"),
        os.path.join(models_dir, "groundingdino_swint_ogc.pth"),
        os.path.join(models_dir, "sam2.1_hiera_tiny.pt"),
    )


@st.cache_resource
def get_models():
    dino_cfg, dino_ckpt, sam2_ckpt = models_paths()
    return load_models(dino_cfg, dino_ckpt, sam2_ckpt)


cam_index = st.number_input("Camera index", min_value=0, max_value=10, value=0)
prompt = st.text_input("Object prompt", value="car. person.")
thresh = st.slider("Confidence threshold", 0.0, 1.0, 0.3, 0.01)
every_n = st.number_input("Process every Nth frame", min_value=1, max_value=30, value=1)
frames_to_process = st.number_input("Frames to process", min_value=30, max_value=5000, value=300, step=30)
save_video = st.checkbox("Save annotated video (mp4)", value=False)
run = st.button("Run")

preview = st.empty()
progress = st.progress(0)

if run:
    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.error("Could not open camera. Try a different camera index (0, 1, 2...).")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    out_path = os.path.join(os.path.dirname(__file__), "webcam_annotated.mp4")

    dino, sam2 = get_models()

    frame_idx = 0
    written = 0
    target = int(frames_to_process)
    step = int(every_n)

    with st.spinner("Processing webcam..."):
        while written < target:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            annotated_bgr, _ = run_segmentation(
                image_bgr=frame_bgr,
                prompt=prompt,
                box_threshold=float(thresh),
                dino_model=dino,
                sam2_predictor=sam2,
            )

            if save_video:
                if writer is None:
                    h, w = annotated_bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(out_path, fourcc, float(fps) / step, (w, h))
                writer.write(annotated_bgr)

            written += 1
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            preview.image(annotated_rgb, use_container_width=True)
            progress.progress(min(written / target, 1.0))

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    if written == 0:
        st.warning("No frames were processed.")
    else:
        st.success(f"Done. Processed {written} frames.")
        if save_video and os.path.exists(out_path):
            with open(out_path, "rb") as f:
                st.download_button(
                    "Download annotated webcam video",
                    data=f,
                    file_name="webcam_annotated.mp4",
                    mime="video/mp4",
                )