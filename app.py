import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pipeline import load_models, run_segmentation


st.set_page_config(page_title="Grounded SAM2 (CPU)", layout="wide")
st.title("Image segmentation (GroundingDINO + SAM2) on CPU")


def _models_paths():
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    dino_ckpt = os.path.join(models_dir, "groundingdino_swint_ogc.pth")
    dino_cfg = os.path.join(models_dir, "GroundingDINO_SwinT_OGC.py")
    sam2_ckpt = os.path.join(models_dir, "sam2.1_hiera_tiny.pt")
    return dino_cfg, dino_ckpt, sam2_ckpt


with st.expander("Setup (checkpoints)", expanded=False):
    dino_cfg, dino_ckpt, sam2_ckpt = _models_paths()
    st.write("Put these files in the `models/` folder next to `app.py`:")
    st.code(
        "\n".join(
            [
                f"- {os.path.basename(dino_cfg)}",
                f"- {os.path.basename(dino_ckpt)}",
                f"- {os.path.basename(sam2_ckpt)}",
            ]
        )
    )


@st.cache_resource
def get_models():
    dino_cfg, dino_ckpt, sam2_ckpt = _models_paths()
    return load_models(dino_cfg, dino_ckpt, sam2_ckpt)


uploaded_files = st.file_uploader(
    "Upload images",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)
prompt = st.text_input(
    "Object prompt (comma or period-separated)",
    value="car. truck. motorbike."
)
thresh = st.slider("Confidence threshold", 0.0, 1.0, 0.3, 0.01)
run = st.button("Run")


if uploaded_files:
    st.caption(f"Selected: {len(uploaded_files)} image(s)")

    # Quick visual preview (originals)
    with st.expander("Preview originals", expanded=len(uploaded_files) <= 4):
        preview_cols = st.columns(min(4, len(uploaded_files)))
        for i, uf in enumerate(uploaded_files):
            try:
                uf.seek(0)
                pil_prev = Image.open(uf).convert("RGB")
            except Exception:
                continue
            with preview_cols[i % len(preview_cols)]:
                st.image(pil_prev, caption=getattr(uf, "name", f"image_{i+1}"), use_container_width=True)

    if not run:
        st.info("Set a prompt and click Run.")
        st.stop()

    dino, sam2_predictor = get_models()
    progress = st.progress(0)
    status = st.empty()

    total = len(uploaded_files)
    for idx, uf in enumerate(uploaded_files, start=1):
        name = getattr(uf, "name", f"image_{idx}")
        status.write(f"Processing {idx}/{total}: `{name}`")

        try:
            uf.seek(0)
            pil = Image.open(uf).convert("RGB")
        except Exception as e:
            st.error(f"Could not read `{name}`: {e}")
            progress.progress(min(idx / total, 1.0))
            continue

        image_rgb = np.array(pil)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        with st.container(border=True):
            st.subheader(name)
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Original")
                st.image(pil, use_container_width=True)

            with col2:
                st.caption("Annotated")
                with st.spinner("Running segmentation..."):
                    annotated_bgr, info = run_segmentation(
                        image_bgr=image_bgr,
                        prompt=prompt,
                        box_threshold=float(thresh),
                        dino_model=dino,
                        sam2_predictor=sam2_predictor,
                    )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)
                st.caption(f"Boxes: {info['boxes']} | Masks: {info['masks']}")

        progress.progress(min(idx / total, 1.0))

    status.write("Done.")
else:
    st.info("Upload one or more images to begin.")
