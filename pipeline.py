import os

import cv2
import numpy as np
import supervision as sv
import torch


def _resize_max(image_bgr: np.ndarray, max_side: int = 800) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale == 1.0:
        return image_bgr
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _normalize_prompt(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    # GroundingDINO likes short phrases separated by periods.
    parts = [p.strip() for p in text.replace(",", ".").split(".") if p.strip()]
    caption = ". ".join(parts)
    if caption and not caption.endswith("."):
        caption += "."
    return caption


def load_models(
    dino_config_path: str,
    dino_checkpoint_path: str,
    sam2_checkpoint_path: str,
):
    device = "cpu"

    if not os.path.exists(dino_config_path):
        raise FileNotFoundError(f"Missing GroundingDINO config: {dino_config_path}")
    if not os.path.exists(dino_checkpoint_path):
        raise FileNotFoundError(f"Missing GroundingDINO checkpoint: {dino_checkpoint_path}")
    if not os.path.exists(sam2_checkpoint_path):
        raise FileNotFoundError(f"Missing SAM2 checkpoint: {sam2_checkpoint_path}")

    try:
        from groundingdino.util.inference import load_model as dino_load_model
    except Exception as e:
        raise RuntimeError(
            "GroundingDINO is not importable. Make sure you installed it from GitHub."
        ) from e

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as e:
        raise RuntimeError("SAM2 is not importable. Make sure you installed it from GitHub.") from e

    dino = dino_load_model(dino_config_path, dino_checkpoint_path, device=device)
    dino.eval()

    # Tiny SAM2.1 model for CPU
    # In the installed SAM2 package, build_sam2 expects a hydra config name/path.
    sam2_model = build_sam2(
        config_file="configs/sam2.1/sam2.1_hiera_t.yaml",
        ckpt_path=sam2_checkpoint_path,
        device=device,
    )
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    return dino, sam2_predictor


def run_segmentation(
    image_bgr: np.ndarray,
    prompt: str,
    box_threshold: float,
    dino_model,
    sam2_predictor,
):
    caption = _normalize_prompt(prompt)
    if not caption:
        raise ValueError("Prompt is empty. Type something like: scratch. dent. missing label")

    image_bgr = _resize_max(image_bgr, 800)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    try:
        from groundingdino.util.inference import predict as dino_predict
        from groundingdino.util.inference import Model as DinoModel
    except Exception as e:
        raise RuntimeError("GroundingDINO inference helpers not found.") from e

    # GroundingDINO's predict() expects a torch.Tensor (C,H,W) with normalization applied.
    dino_image = DinoModel.preprocess_image(image_bgr=image_bgr)

    with torch.inference_mode():
        # Returns boxes in (cx, cy, w, h) normalized to [0,1]
        boxes, scores, phrases = dino_predict(
            model=dino_model,
            image=dino_image,
            caption=caption,
            box_threshold=float(box_threshold),
            text_threshold=0.25,
            device="cpu",
        )

    if boxes is None or len(boxes) == 0:
        return image_bgr, {"boxes": 0, "masks": 0}

    h, w = image_rgb.shape[:2]
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    else:
        boxes = np.asarray(boxes)

    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    else:
        scores = np.asarray(scores)
    scores = scores.reshape(-1)

    # cxcywh (norm) -> xyxy (px)
    cx = boxes[:, 0] * w
    cy = boxes[:, 1] * h
    bw = boxes[:, 2] * w
    bh = boxes[:, 3] * h
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2
    xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    # Clamp
    xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0, w - 1)
    xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0, h - 1)

    # SAM2 expects RGB image set once, then predict with boxes.
    sam2_predictor.set_image(image_rgb)

    all_masks = []
    for box in xyxy:
        masks, mask_scores, _ = sam2_predictor.predict(
            box=box,
            multimask_output=False,
        )
        if masks is None or len(masks) == 0:
            continue
        all_masks.append(masks[0].astype(bool))

    if not all_masks:
        return image_bgr, {"boxes": int(len(xyxy)), "masks": 0}

    mask_stack = np.stack(all_masks, axis=0)

    labels = []
    for i in range(len(xyxy)):
        p = phrases[i] if i < len(phrases) else "object"
        s = float(scores[i]) if i < len(scores) else 0.0
        labels.append(f"{p} {s:.2f}")

    det = sv.Detections(
        xyxy=xyxy,
        confidence=scores.astype(np.float32),
        class_id=np.zeros((len(xyxy),), dtype=int),
        mask=mask_stack,
    )

    # box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator()
    mask_annotator = sv.MaskAnnotator(opacity=0.5)

    annotated = image_bgr.copy()
    annotated = mask_annotator.annotate(scene=annotated, detections=det)
    # annotated = box_annotator.annotate(scene=annotated, detections=det)
    annotated = label_annotator.annotate(scene=annotated, detections=det, labels=labels)

    return annotated, {"boxes": int(len(xyxy)), "masks": int(mask_stack.shape[0])}
