from __future__ import annotations

import argparse
import json
import logging
import math
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import openslide
import pandas as pd
import timm
import torch
from timm.layers import SwiGLUPacked
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_uni2(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    model = timm.create_model(pretrained=False, **kwargs)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


class Virchow2(torch.nn.Module):
    """Virchow2 tile embedding: concat(class token, mean of patch tokens) = 2560-d."""

    def __init__(self, checkpoint: Path):
        super().__init__()
        import safetensors.torch

        self.model = timm.create_model(
            "vit_huge_patch14_224", pretrained=False, img_size=224, init_values=1e-5, num_classes=0,
            reg_tokens=4, mlp_ratio=5.3375, global_pool="", dynamic_img_size=True,
            mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU,
        )
        self.model.load_state_dict(safetensors.torch.load_file(str(checkpoint)), strict=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.model(images)  # [B, 1 + 4 registers + 256, 1280]
        return torch.cat([tokens[:, 0], tokens[:, 5:].mean(1)], dim=-1)


ENCODERS = {
    # name: (builder, resize interpolation, h5 tag)
    "uni2": (build_uni2, transforms.InterpolationMode.BILINEAR, "UNI2-h"),
    "virchow2": (lambda checkpoint, device: Virchow2(checkpoint).eval().to(device), transforms.InterpolationMode.BICUBIC, "Virchow2"),
}


def slide_mpp(slide: openslide.OpenSlide) -> tuple[float, str]:
    value = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if value is not None:
        return float(value), "openslide.mpp-x"
    objective = slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
    if objective is not None:
        return 10.0 / float(objective), "objective-power approximation"
    return 0.25, "fallback 40x=0.25um/px"


def choose_read_geometry(slide: openslide.OpenSlide, target_mpp: float, patch_size: int) -> tuple[int, int, int, float, str]:
    mpp0, source = slide_mpp(slide)
    target_downsample = target_mpp / mpp0
    level = min(range(slide.level_count), key=lambda index: abs(math.log(slide.level_downsamples[index] / target_downsample)))
    level_downsample = float(slide.level_downsamples[level])
    level0_span = int(round(patch_size * target_downsample))
    read_size = max(1, int(round(level0_span / level_downsample)))
    return level, read_size, level0_span, mpp0, source


def tissue_mask(slide: openslide.OpenSlide, max_side: int = 2048, ignore_black: bool = False) -> tuple[np.ndarray, float, float]:
    width, height = slide.dimensions
    scale = min(1.0, max_side / max(width, height))
    thumb_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    image = np.asarray(slide.get_thumbnail(thumb_size).convert("RGB"))
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Some CAMELYON17 scans pad unscanned area with black; Otsu over it splits black/white, not tissue.
    pixels = saturation[gray > 30].reshape(-1, 1) if ignore_black else saturation
    otsu_threshold, _ = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(20, int(otsu_threshold))
    mask = ((saturation >= threshold) & (gray < 235) & (gray > 30 if ignore_black else True)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    components, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    minimum = max(16, int(mask.size * 1e-5))
    for component in range(1, components):
        if stats[component, cv2.CC_STAT_AREA] >= minimum:
            cleaned[labels == component] = 1
    return cleaned.astype(bool), thumb_size[0] / width, thumb_size[1] / height


def annotation_polygons(zip_path: Path, slide_id: str) -> list[tuple[np.ndarray, bool]]:
    if not zip_path.exists():
        return []
    member = f"{slide_id}.xml"
    with zipfile.ZipFile(zip_path) as archive:
        if member not in archive.namelist():
            return []
        root = ET.fromstring(archive.read(member))
    polygons: list[tuple[np.ndarray, bool]] = []
    for annotation in root.findall(".//Annotation"):
        group = annotation.attrib.get("PartOfGroup", "")
        negative = group in ("_2", "normal")  # CAMELYON16 exclusion group / CAMELYON17 "normal"
        points = []
        for coordinate in annotation.findall(".//Coordinate"):
            points.append((float(coordinate.attrib["X"]), float(coordinate.attrib["Y"])))
        if len(points) >= 3:
            polygons.append((np.asarray(points, dtype=np.float64), negative))
    return polygons


def rasterize_tumor(polygons: list[tuple[np.ndarray, bool]], shape: tuple[int, int], sx: float, sy: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    # Rasterize positive regions first and exclusion holes second so the XML
    # member order cannot alter the resulting lesion mask.
    for negative in (False, True):
        for points, is_negative in polygons:
            if is_negative != negative:
                continue
            scaled = np.rint(points * np.asarray([sx, sy])).astype(np.int32)
            cv2.fillPoly(mask, [scaled], 0 if negative else 1)
    return mask.astype(bool)


def box_fraction(mask: np.ndarray, x0: int, y0: int, span: int, sx: float, sy: float) -> float:
    left = max(0, min(mask.shape[1] - 1, int(math.floor(x0 * sx))))
    top = max(0, min(mask.shape[0] - 1, int(math.floor(y0 * sy))))
    right = max(left + 1, min(mask.shape[1], int(math.ceil((x0 + span) * sx))))
    bottom = max(top + 1, min(mask.shape[0], int(math.ceil((y0 + span) * sy))))
    return float(mask[top:bottom, left:right].mean())


def grid_coordinates(slide: openslide.OpenSlide, level0_span: int, minimum_tissue: float, ignore_black: bool = False) -> tuple[list[tuple[int, int]], np.ndarray, tuple[float, float]]:
    mask, sx, sy = tissue_mask(slide, ignore_black=ignore_black)
    width, height = slide.dimensions
    coordinates, fractions = [], []
    for y in range(0, max(1, height - level0_span + 1), level0_span):
        for x in range(0, max(1, width - level0_span + 1), level0_span):
            fraction = box_fraction(mask, x, y, level0_span, sx, sy)
            if fraction >= minimum_tissue:
                coordinates.append((x, y))
                fractions.append(fraction)
    return coordinates, np.asarray(fractions, dtype=np.float32), (sx, sy)


def extract_slide(
    wsi_path: Path,
    output_path: Path,
    annotation_zip: Path,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    patch_size: int,
    target_mpp: float,
    minimum_tissue: float,
    encoder: str = "uni2",
    coords_from: Path | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    slide = openslide.OpenSlide(str(wsi_path))
    try:
        level, read_size, level0_span, mpp0, mpp_source = choose_read_geometry(slide, target_mpp, patch_size)
        if coords_from is not None:
            # Re-encode exactly the patches of an existing feature file (paired bags across encoders).
            with h5py.File(coords_from, "r") as reference:
                if int(reference.attrs["level0_span"]) != level0_span:
                    raise ValueError(f"level0_span mismatch with {coords_from}")
                coordinates = [tuple(map(int, xy)) for xy in reference["coords"][:]]
                tissue_fraction = reference["tissue_fraction"][:]
                tumor_fraction = reference["tumor_fraction"][:]
                annotated = bool(reference.attrs["annotation_available"])
                mask_mode = str(reference.attrs.get("tissue_mask", "otsu"))
        else:
            coordinates, tissue_fraction, scales = grid_coordinates(slide, level0_span, minimum_tissue)
            mask_mode = "otsu"
            # Black-padded scans make Otsu split black/white and keep almost no tissue. Switch only
            # when that clearly happened (CAMELYON17: 6/500 slides below 2%, all others above 84%),
            # so every other slide keeps identical patches.
            fallback = grid_coordinates(slide, level0_span, minimum_tissue, ignore_black=True)
            if len(coordinates) < 0.5 * len(fallback[0]):
                coordinates, tissue_fraction, scales = fallback
                mask_mode = "otsu_ignore_black"
            if not coordinates:
                raise ValueError(f"No tissue patches retained for {wsi_path.name}")
            polygons = annotation_polygons(annotation_zip, wsi_path.stem)
            tumor_mask = rasterize_tumor(polygons, (max(1, int(round(slide.dimensions[1] * scales[1]))), max(1, int(round(slide.dimensions[0] * scales[0])))), *scales)
            tumor_fraction = np.asarray(
                [box_fraction(tumor_mask, x, y, level0_span, *scales) for x, y in coordinates],
                dtype=np.float32,
            )
            annotated = bool(polygons)
        transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=ENCODERS[encoder][1]),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        chunks: list[np.ndarray] = []
        amp_enabled = device.type == "cuda"
        for start in range(0, len(coordinates), batch_size):
            images = []
            for x, y in coordinates[start:start + batch_size]:
                image = slide.read_region((x, y), level, (read_size, read_size)).convert("RGB")
                images.append(transform(image))
            tensor = torch.stack(images).to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                features = model(tensor)
            chunks.append(features.float().cpu().numpy())
        embedding = np.concatenate(chunks, axis=0).astype(np.float16)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tmp.h5")
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("features", data=embedding, compression="gzip", compression_opts=1)
            handle.create_dataset("coords", data=np.asarray(coordinates, dtype=np.int64), compression="gzip", compression_opts=1)
            handle.create_dataset("tissue_fraction", data=tissue_fraction, compression="gzip", compression_opts=1)
            handle.create_dataset("tumor_fraction", data=tumor_fraction, compression="gzip", compression_opts=1)
            handle.attrs.update({
                "patch_size_px_at_target_mpp": patch_size,
                "target_mpp": target_mpp,
                "target_magnification_approx": 10.0 / target_mpp,
                "minimum_tissue_fraction": minimum_tissue,
                "level": level,
                "read_size_at_level": read_size,
                "level0_span": level0_span,
                "level0_mpp": mpp0,
                "mpp_source": mpp_source,
                "feature_dim": embedding.shape[1],
                "feature_dtype": "float16",
                "encoder": ENCODERS[encoder][2],
                "annotation_available": annotated,
                "tissue_mask": mask_mode,
            })
        temporary.replace(output_path)
        return {
            "slide_id": wsi_path.stem,
            "patches": len(coordinates),
            "tumor_positive_patches": int((tumor_fraction > 0).sum()),
            "seconds": time.perf_counter() - started,
            "mpp0": mpp0,
            "mpp_source": mpp_source,
        }
    finally:
        slide.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotation-zip", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--target-mpp", type=float, default=0.5)
    parser.add_argument("--minimum-tissue", type=float, default=0.50)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--label", type=int, choices=(0, 1), default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--encoder", choices=sorted(ENCODERS), default="uni2")
    parser.add_argument("--coords-from", type=Path, default=None, help="directory of feature files whose patches to re-encode")
    args = parser.parse_args()
    cv2.setNumThreads(args.cpu_threads)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    frame = pd.read_csv(args.csv)
    if args.label is not None:
        frame = frame[frame.label == args.label].reset_index(drop=True)
    frame = frame.iloc[args.shard_index::args.num_shards].reset_index(drop=True)
    if args.max_slides is not None:
        frame = frame.head(args.max_slides)
    device = torch.device(args.device)
    model = ENCODERS[args.encoder][0](args.checkpoint, device)
    log_path = args.log or args.output_dir / f"extract_shard{args.shard_index}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                entry = json.loads(line)
                if entry.get("status") == "ok":  # failed slides are retried
                    completed.add(entry["slide_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    for row in frame.itertuples(index=False):
        output = args.output_dir / f"{row.slide_id}.h5"
        if output.exists() and not args.overwrite:
            logging.info("skip existing %s", row.slide_id)
            continue
        if row.slide_id in completed and not args.overwrite:
            continue
        try:
            result = extract_slide(
                Path(row.wsi_path), output, args.annotation_zip, model, device,
                args.batch_size, args.patch_size, args.target_mpp, args.minimum_tissue,
                args.encoder, args.coords_from / f"{row.slide_id}.h5" if args.coords_from else None,
            )
            result["status"] = "ok"
            logging.info("%s", result)
        except Exception as error:
            result = {"slide_id": row.slide_id, "status": "error", "error": repr(error)}
            logging.exception("failed %s", row.slide_id)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
