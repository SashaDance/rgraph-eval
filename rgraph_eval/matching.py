"""Assign identities once, using only the first observation of each video."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment


def _observations(root: Path, frame: dict):
    """Use opaque track IDs as keys. No descriptions from future frames."""
    name = f"frame_{frame['frame_index']:06d}.png"
    with Image.open(root / "frames" / name) as image:
        rgb = image.convert("RGB")
    masks, crops = {}, []
    for node in frame["nodes"]:
        if node["status"] != "visible":
            continue
        key = node["entity_id"]
        with Image.open(root / "masks" / key / name) as image:
            mask = image.convert("L").point(lambda x: 255 if x else 0)
        if mask.size != rgb.size:
            raise ValueError(f"{root}: RGB and mask dimensions differ for {key}")
        bbox = mask.getbbox()
        if bbox is None:
            continue
        masks[key] = np.asarray(mask.resize((320, 240), Image.Resampling.NEAREST)) > 0
        crop = rgb.crop(bbox)
        crop.paste((127, 127, 127), mask=ImageOps.invert(mask.crop(bbox)))
        crops.append(ImageOps.pad(crop, (224, 224), color=(127, 127, 127)))
    return masks, crops


def _assign(ref, pred, similarities, min_iou, min_cosine, ref_robots, pred_robots):
    # A cardinality bonus larger than any possible total similarity difference
    # prioritizes the number of eligible matches, then their combined quality.
    weights = np.zeros((len(pred), len(ref)))
    bonus = min(weights.shape) + 1
    candidates = []
    for i, (p, pm) in enumerate(pred.items()):
        for j, (r, rm) in enumerate(ref.items()):
            iou = float((pm & rm).sum()) / max(int((pm | rm).sum()), 1)
            cosine = float(similarities[i, j])
            same_kind = (p in pred_robots) == (r in ref_robots)
            eligible = same_kind and iou >= min_iou and cosine >= min_cosine
            if eligible:
                weights[i, j] = bonus + (iou + cosine) / 2
            candidates.append(
                dict(
                    prediction=p, reference=r, iou=iou, cosine=cosine, eligible=eligible
                )
            )
    rows, cols = linear_sum_assignment(weights, maximize=True)
    pids, rids = list(pred), list(ref)
    mapping = {pids[i]: rids[j] for i, j in zip(rows, cols) if weights[i, j]}
    return mapping, candidates


class PrefixMatcher:
    """CLIP semantics and mask IoU for videos with a shared initial observation."""

    model_id = "openai/clip-vit-base-patch32"
    revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

    def __init__(self, min_iou=0.30, min_cosine=0.80, device="cpu"):
        if not (0 < min_iou <= 1 and 0 < min_cosine <= 1):
            raise ValueError("Both thresholds must be in (0, 1]")
        self.min_iou = min_iou
        self.min_cosine = min_cosine
        self.device = device
        self._model = None

    def _encode(self, crops):
        try:
            import torch
            from transformers import CLIPVisionModelWithProjection
        except ImportError as exc:
            raise ImportError(
                "Install rgraph-eval[match] or supply an identity map"
            ) from exc
        if self._model is None:
            self._model = (
                CLIPVisionModelWithProjection.from_pretrained(
                    self.model_id, revision=self.revision
                )
                .to(self.device)
                .eval()
            )
        # CLIP image normalization, after aspect-preserving padding to 224 square.
        pixels = np.stack([np.asarray(c) for c in crops]).astype(np.float32) / 255
        pixels -= [0.48145466, 0.4578275, 0.40821073]
        pixels /= [0.26862954, 0.26130258, 0.27577711]
        batch = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device)
        with torch.inference_mode():
            features = self._model(pixel_values=batch).image_embeds
            return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()

    def match(self, reference, prediction, ref_frame, pred_frame):
        ref, rc = _observations(reference, ref_frame)
        pred, pc = _observations(prediction, pred_frame)
        audit = dict(
            method="first_frame_clip_iou",
            model=self.model_id,
            revision=self.revision,
            min_iou=self.min_iou,
            min_cosine=self.min_cosine,
            candidates=[],
        )
        if not ref or not pred:
            return {}, audit
        embeddings = self._encode(pc + rc)
        similarities = embeddings[: len(pc)] @ embeddings[len(pc) :].T

        def robots(frame):
            return {n["entity_id"] for n in frame["nodes"] if n["role"] == "robot"}

        mapping, audit["candidates"] = _assign(
            ref,
            pred,
            similarities,
            self.min_iou,
            self.min_cosine,
            robots(ref_frame),
            robots(pred_frame),
        )
        return mapping, audit
