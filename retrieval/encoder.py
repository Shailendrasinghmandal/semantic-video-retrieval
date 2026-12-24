"""Pretrained CLIP inference. No training or dataset-specific rules."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
PREPROCESSING = "letterbox-224-rgb-clip-mean-v1"


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError("Invalid or zero embedding")
    return vectors / norms


def letterbox(image: Image.Image) -> Image.Image:
    # Fit entire landscape frame instead of cropping away the edges.
    return ImageOps.pad(
        image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC,
        color=(123, 117, 104), centering=(0.5, 0.5),
    )


class ClipEncoder:
    def __init__(self, device="auto", threads=4):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu")
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device(device)
        self.device_name = (
            torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda" else "CPU"
        )
        self.processor = CLIPProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=False
        )
        self.model = CLIPModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=False
        ).eval().to(self.device)

    @property
    def identity(self):
        return {
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "preprocessing": PREPROCESSING, "embedding_dtype": "float32",
        }

    def encode_images(self, images):
        images = [letterbox(im) for im in images]
        inputs = self.processor(
            images=images, return_tensors="pt", do_resize=False, do_center_crop=False
        )
        with self.torch.inference_mode():
            vectors = self.model.get_image_features(
                pixel_values=inputs["pixel_values"].to(self.device)
            )
        return normalize(vectors.float().cpu().numpy())

    def encode_text(self, texts):
        inputs = self.processor(
            text=list(texts), return_tensors="pt", padding=True, truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
        )
        with self.torch.inference_mode():
            vectors = self.model.get_text_features(
                input_ids=inputs["input_ids"].to(self.device),
                attention_mask=inputs["attention_mask"].to(self.device),
            )
        return normalize(vectors.float().cpu().numpy())
