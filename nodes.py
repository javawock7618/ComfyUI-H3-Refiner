"""ComfyUI-H3-Refiner: All-in-one Face & Dual-Hand refiner for MiniMax-H3."""

from __future__ import annotations

import asyncio
import base64
import copy
import gc
import inspect
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import folder_paths
import nodes as comfy_nodes

# ----------------------------------------------------------------------------
# Constants & Caches
# ----------------------------------------------------------------------------

_DETECTOR_CACHE: dict[str, object] = {}
_REC_CACHE: dict[str, object] = {}
_SAM_CACHE: dict[str, tuple[str, object]] = {}
_FACE_SCAN_CACHE: dict[str, dict] = {}

_VIDEO_EXTS = (
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".ts", ".gif"
)

# Tuned internal defaults (removed from UI to keep controls focused)
_FACE_CROP_FACTOR = 2.5
_HAND_CROP_FACTOR = 3.0
_FACE_SMOOTH = 21
_HAND_SMOOTH = 5
_FACE_MASK_DILATION = 16
_HAND_MASK_DILATION = 6
_COLOUR_MATCH = 0.90
_EDGE_FADE_FRAMES = 4
_FIXED_CFG = 1.0
_REFINE_MAX_SHIFT = 5.0

_GLYPHS = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


# ----------------------------------------------------------------------------
# Progress & Server Routes
# ----------------------------------------------------------------------------

def _send_progress(node_id, stage: str, progress: float):
    try:
        from server import PromptServer

        PromptServer.instance.send_sync(
            "h3_refiner/progress",
            {
                "node_id": str(node_id) if node_id is not None else "",
                "stage": str(stage),
                "progress": float(max(0.0, min(1.0, progress))),
            },
        )
    except Exception:
        pass


def _resolve_video_path(value: str) -> str:
    v = str(value or "").strip().strip('"').strip("'")
    if not v:
        return ""
    if os.path.isfile(v):
        return v
    try:
        p = folder_paths.get_annotated_filepath(v)
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    try:
        inp = folder_paths.get_input_directory()
        cand = os.path.join(inp, v)
        if os.path.isfile(cand):
            return cand
    except Exception:
        pass
    return ""


def _input_video_list() -> list[dict]:
    out = []
    try:
        root = folder_paths.get_input_directory()
        for f in sorted(os.listdir(root)):
            full = os.path.join(root, f)
            if os.path.isfile(full) and f.lower().endswith(_VIDEO_EXTS):
                out.append({"name": f, "path": full})
    except Exception:
        pass
    return out


_ROUTES_REGISTERED = False


def register_routes():
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    routes = getattr(getattr(PromptServer, "instance", None), "routes", None)
    if routes is None:
        return
    _ROUTES_REGISTERED = True

    @routes.get("/h3_refiner/videos")
    async def _list_videos(_request):
        return web.json_response({"videos": _input_video_list()})

    @routes.get("/h3_refiner/preview")
    async def _preview_video(request):
        raw = request.query.get("path", "")
        path = _resolve_video_path(raw)
        if not path or not os.path.isfile(path):
            return web.json_response({"error": "Video not found"}, status=404)
        if os.path.splitext(path)[1].lower() not in _VIDEO_EXTS:
            return web.json_response({"error": "Not a video file"}, status=400)
        return web.FileResponse(path)

    @routes.post("/h3_refiner/upload")
    async def _upload_video(request):
        try:
            reader = await request.multipart()
            field = await reader.next()
            if field is None:
                return web.json_response({"error": "No file field"}, status=400)
            filename = os.path.basename(field.filename or "uploaded_video.mp4")
            inp = folder_paths.get_input_directory()
            os.makedirs(inp, exist_ok=True)
            dst = os.path.join(inp, filename)
            stem, ext = os.path.splitext(filename)
            idx = 1
            while os.path.exists(dst):
                dst = os.path.join(inp, f"{stem}_{idx}{ext}")
                idx += 1
            with open(dst, "wb") as f:
                while True:
                    chunk = await field.read_chunk(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            return web.json_response({"name": os.path.basename(dst), "path": dst})
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"error": str(exc)}, status=500)

    @routes.post("/h3_refiner/scan_faces")
    async def _scan_faces_route(request):
        try:
            params = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        loop = asyncio.get_event_loop()
        try:
            data = await loop.run_in_executor(None, _scan_faces_worker, params)
            return web.json_response(data)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"error": str(exc)}, status=200)


# ----------------------------------------------------------------------------
# Video Loader (ComfyUI API with OpenCV fallback)
# ----------------------------------------------------------------------------

def _load_video_file(path: str, fallback_fps: float = 24.0):
    """Return (images [B,H,W,3] float32 0..1, audio_dict_or_None, fps)."""
    try:
        from comfy_api.input_impl import VideoFromFile

        comps = VideoFromFile(path).get_components()
        imgs = comps.images
        fps = float(comps.frame_rate or fallback_fps)
        aud = None
        if comps.audio is not None:
            aud = {
                "waveform": comps.audio["waveform"],
                "sample_rate": int(comps.audio["sample_rate"]),
            }
        return imgs, aud, fps
    except Exception:
        import cv2

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or fallback_fps)
        if fps <= 0:
            fps = fallback_fps
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = bgr[..., ::-1].copy()
                frames.append(torch.from_numpy(rgb).float() / 255.0)
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"Decoded 0 frames from video: {path}")
        return torch.stack(frames, dim=0), None, fps


# ----------------------------------------------------------------------------
# Detector & SAM Model Helpers
# ----------------------------------------------------------------------------

def _detector_list() -> list[str]:
    names: list[str] = []
    for key in ("ultralytics_bbox", "ultralytics", "ultralytics_segm"):
        try:
            names.extend(folder_paths.get_filename_list(key))
        except Exception:
            pass
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out or ["face_yolov8m.pt", "hand_yolov8s.pt"]


def _default_detector(keyword: str, fallback: str) -> str:
    dets = _detector_list()
    for d in dets:
        if keyword.lower() in d.lower():
            return d
    return dets[0] if dets else fallback


def _load_detector(name: str):
    if name in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[name]
    path = None
    for key in ("ultralytics_bbox", "ultralytics", "ultralytics_segm"):
        try:
            path = folder_paths.get_full_path(key, name)
        except Exception:
            path = None
        if path:
            break
    if path is None:
        base = getattr(folder_paths, "models_dir", "models")
        for sub in ("ultralytics/bbox", "ultralytics", "ultralytics/segm"):
            cand = os.path.join(base, *sub.split("/"), name)
            if os.path.exists(cand):
                path = cand
                break
    if path is None:
        raise FileNotFoundError(
            f"Detector '{name}' not found in ComfyUI/models/ultralytics/(bbox|segm)."
        )
    from ultralytics import YOLO

    model = YOLO(path)
    _DETECTOR_CACHE[name] = model
    return model


def _sam_model_list() -> list[str]:
    names: list[str] = ["none"]
    found: list[str] = []
    try:
        found.extend(folder_paths.get_filename_list("sams"))
    except Exception:
        pass
    try:
        sams_dir = os.path.join(getattr(folder_paths, "models_dir", "models"), "sams")
        if os.path.isdir(sams_dir):
            for fn in sorted(os.listdir(sams_dir)):
                if fn.lower().endswith((".pth", ".pt", ".safetensors")):
                    found.append(fn)
    except Exception:
        pass
    presets = ["sam2.1_b.pt", "sam2.1_s.pt", "mobile_sam.pt"]
    seen = set(names)
    for n in found + presets:
        if n not in seen:
            seen.add(n)
            names.append(n)
    return names


def _resolve_sam_path(name: str) -> tuple[str, bool]:
    try:
        p = folder_paths.get_full_path("sams", name)
        if p and os.path.isfile(p):
            return p, True
    except Exception:
        pass
    sams_dir = os.path.join(getattr(folder_paths, "models_dir", "models"), "sams")
    cand = os.path.join(sams_dir, name)
    if os.path.isfile(cand):
        return cand, True
    if os.path.isfile(name):
        return name, True
    return cand, False


def _is_ultralytics_sam(name: str) -> bool:
    low = os.path.basename(name).lower()
    return low.endswith(".pt") or "sam2" in low or "mobile_sam" in low or "fastsam" in low


def _infer_vit_type(name: str) -> str:
    low = os.path.basename(name).lower()
    if "vit_h" in low:
        return "vit_h"
    if "vit_l" in low:
        return "vit_l"
    return "vit_b"


def _load_builtin_sam(name: str):
    if not name or name == "none":
        return None, None
    if name in _SAM_CACHE:
        return _SAM_CACHE[name]

    path, exists = _resolve_sam_path(name)
    if _is_ultralytics_sam(name):
        from ultralytics import SAM

        os.makedirs(os.path.dirname(path), exist_ok=True)
        model = SAM(path)
        _SAM_CACHE[name] = ("ultralytics", model)
        return "ultralytics", model

    if not exists:
        raise FileNotFoundError(
            f"SAM model '{name}' not found in ComfyUI/models/sams/. "
            "Place it there or pick an Ultralytics preset (sam2.1_b.pt / mobile_sam.pt)."
        )
    try:
        from segment_anything import sam_model_registry, SamPredictor
    except ImportError as exc:
        raise ImportError(
            f"Loading '{name}' requires 'segment_anything', or switch SAM Model to 'sam2.1_b.pt'."
        ) from exc

    mtype = _infer_vit_type(name)
    sam = sam_model_registry[mtype](checkpoint=path)
    sam.eval()
    predictor = SamPredictor(sam)
    _SAM_CACHE[name] = ("segment_anything", predictor)
    return "segment_anything", predictor


# ----------------------------------------------------------------------------
# Geometry, Image & Drawing Helpers
# ----------------------------------------------------------------------------

def _to_bgr_u8(img: torch.Tensor) -> np.ndarray:
    """Safe conversion from float32/float16/bfloat16 RGB [H,W,C] tensor to BGR uint8."""
    a = (img[..., :3].detach().float().clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return a[..., ::-1].copy()


def _box_size(box, target_type: str) -> float:
    w = max(float(box[2]) - float(box[0]), 1.0)
    h = max(float(box[3]) - float(box[1]), 1.0)
    return max(w, h) if target_type == "hand" else h


def _iou_box(a, b) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (
        max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
        + max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
        - inter
    )
    return inter / ua if ua > 1e-6 else 0.0


def _interp_gaps(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    n = len(vals)
    idx = np.arange(n)
    if not valid.any():
        return np.zeros(n, dtype=np.float64)
    return np.interp(idx, idx[valid], vals[valid])


def _smooth(vals: np.ndarray, window: int, method: str = "gaussian") -> np.ndarray:
    n = len(vals)
    if window <= 1 or n < 3:
        return vals
    w = min(int(window), n)
    if w % 2 == 0:
        w = max(3, w - 1) if w >= n else w + 1
    if w < 3 or w > n:
        return vals
    pad = w // 2
    padded = np.pad(vals, pad, mode="reflect")
    if method == "savgol":
        try:
            from scipy.signal import savgol_filter

            polyorder = 2 if w >= 5 else 1
            return np.asarray(savgol_filter(padded, w, polyorder))[pad : pad + n]
        except Exception:
            method = "gaussian"
    x = np.arange(w, dtype=np.float64) - pad
    sigma = max(w / 6.0, 0.5)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return np.convolve(padded, kernel, mode="valid")[:n]


def _affine_crop(img: torch.Tensor, box: tuple, cw: int, ch: int) -> torch.Tensor:
    x, y, bw, bh = box
    _, H, W, _ = img.shape
    src = img[..., :3].movedim(-1, 1).float()
    theta = torch.tensor(
        [[[bw / W, 0.0, (2.0 * x + bw) / W - 1.0],
          [0.0, bh / H, (2.0 * y + bh) / H - 1.0]]],
        dtype=torch.float32,
        device=src.device,
    )
    grid = F.affine_grid(theta, (1, 3, int(ch), int(cw)), align_corners=False)
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.movedim(1, -1).to(img.dtype)


def _dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable 2D square dilation via 1D max_pool2d (mathematically identical to (2r+1)x(2r+1), up to 48x faster)."""
    r = int(radius)
    if r <= 0:
        return mask
    k = 2 * r + 1
    m = F.max_pool2d(mask, (1, k), stride=1, padding=(0, r))
    return F.max_pool2d(m, (k, 1), stride=1, padding=(r, 0))


def _gaussian_blur_mask(mask: torch.Tensor, feather: int) -> torch.Tensor:
    if feather <= 0:
        return mask
    k = 2 * int(feather) + 1
    shortest = min(mask.shape[-2], mask.shape[-1])
    if shortest <= k:
        k = max(3, int(shortest / 2) | 1)
    sigma = max(k / 6.0, 0.5)
    x = torch.arange(k, device=mask.device, dtype=torch.float32) - k // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(mask.dtype)
    pad = k // 2
    m = F.conv2d(F.pad(mask, (pad, pad, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="replicate"), g.view(1, 1, k, 1))
    return m


def _aa_prefilter_rgb(patch_nchw: torch.Tensor, mag: float) -> torch.Tensor:
    """Separable Gaussian anti-aliasing pre-filter for RGB [N, C, H, W] crops before
    downsampling via F.grid_sample(..., mode='bilinear').
    Eliminates downsampling aliasing and high-frequency VAE grain shimmer when
    stitching 512/768px refined crops back into smaller target boxes (mag > 1.25).
    """
    if mag <= 1.25:
        return patch_nchw
    sigma = min(0.42 * float(mag), 6.0)
    r = max(1, min(int(np.ceil(2.0 * sigma)), 16))
    k = 2 * r + 1
    shortest = min(int(patch_nchw.shape[-2]), int(patch_nchw.shape[-1]))
    if shortest <= k:
        r = max(1, (shortest // 4))
        k = 2 * r + 1
    x = torch.arange(k, device=patch_nchw.device, dtype=torch.float32) - r
    g = torch.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g = (g / g.sum()).to(patch_nchw.dtype)
    c = int(patch_nchw.shape[1])
    gh = g.view(1, 1, 1, k).expand(c, 1, 1, k)
    gv = g.view(1, 1, k, 1).expand(c, 1, k, 1)
    y = F.conv2d(F.pad(patch_nchw, (r, r, 0, 0), mode="replicate"), gh, groups=c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), gv, groups=c)
    return y


def _feather_mask(h: int, w: int, feather: int, device, dtype) -> torch.Tensor:
    m = torch.ones((h, w), device=device, dtype=dtype)
    f = int(max(0, min(feather, min(h, w) // 2 - 1)))
    if f <= 0:
        return m
    ramp = 0.5 - 0.5 * torch.cos(
        torch.linspace(0, np.pi, f + 2, device=device, dtype=dtype)[1:-1]
    )
    m[:f, :] *= ramp.view(-1, 1)
    m[h - f :, :] *= ramp.flip(0).view(-1, 1)
    m[:, :f] *= ramp.view(1, -1)
    m[:, w - f :] *= ramp.flip(0).view(1, -1)
    return m


def _ellipse_mask(ch: int, cw: int, rect, dilation: int, feather: int, device, dtype) -> torch.Tensor:
    m = torch.zeros((1, 1, int(ch), int(cw)), device=device, dtype=torch.float32)
    rx0, ry0, rw, rh = rect
    rx0 -= dilation
    ry0 -= dilation
    rw += 2 * dilation
    rh += 2 * dilation
    yy = torch.arange(ch, device=device, dtype=torch.float32).view(-1, 1)
    xx = torch.arange(cw, device=device, dtype=torch.float32).view(1, -1)
    ccx, ccy = rx0 + rw / 2.0, ry0 + rh / 2.0
    radx, rady = max(rw / 2.0, 1.0), max(rh / 2.0, 1.0)
    m[0, 0] = (((xx - ccx) / radx) ** 2 + ((yy - ccy) / rady) ** 2 <= 1.0).float()
    return _gaussian_blur_mask(m, feather).clamp(0, 1).to(dtype)


def _text_width(text: str, scale: int) -> int:
    pad, adv = 2 * scale, 6 * scale
    return max(0, len(text) * adv - scale) + 2 * pad


def _draw_label(img: torch.Tensor, x: int, y: int, text: str, scale: int, fg, bg) -> None:
    H, W, _ = img.shape
    pad, adv = 2 * scale, 6 * scale
    bw = max(0, len(text) * adv - scale) + 2 * pad
    bh = 7 * scale + 2 * pad
    x0 = max(0, min(x, max(0, W - bw)))
    y0 = max(0, min(y, max(0, H - bh)))
    x1, y1 = min(W, x0 + bw), min(H, y0 + bh)
    if x1 <= x0 or y1 <= y0:
        return
    bg_t = torch.tensor(bg, dtype=img.dtype, device=img.device)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * 0.35 + bg_t * 0.65
    fg_t = torch.tensor(fg, dtype=img.dtype, device=img.device)
    px = x0 + pad
    for ch in text.upper():
        rows = _GLYPHS.get(ch)
        if rows is not None:
            for r, row in enumerate(rows):
                for c, on in enumerate(row):
                    if on == "1":
                        gx, gy = px + c * scale, y0 + pad + r * scale
                        if gx < W and gy < H:
                            img[gy : min(gy + scale, H), gx : min(gx + scale, W)] = fg_t
        px += adv


def _draw_box_outline(img: torch.Tensor, box: tuple, colour, thickness: int = 2) -> None:
    H, W, _ = img.shape
    x, y, bw, bh = box
    x0 = max(0, min(int(round(x)), W - 1))
    y0 = max(0, min(int(round(y)), H - 1))
    x1 = max(x0 + 1, min(int(round(x + bw)), W))
    y1 = max(y0 + 1, min(int(round(y + bh)), H))
    t = max(1, min(thickness, x1 - x0, y1 - y0))
    c = torch.tensor(colour, dtype=img.dtype, device=img.device)
    img[y0 : y0 + t, x0:x1] = c
    img[y1 - t : y1, x0:x1] = c
    img[y0:y1, x0 : x0 + t] = c
    img[y0:y1, x1 - t : x1] = c


# ----------------------------------------------------------------------------
# Face Identity, Full-Video Scanner & Robust Multi-Person Tracking
# ----------------------------------------------------------------------------

def _try_get_face_app(pack: str = "buffalo_l"):
    """Load InsightFace ArcFace recognizer if installed; otherwise return None cleanly."""
    if pack in _REC_CACHE:
        return _REC_CACHE[pack]
    try:
        import insightface

        root = os.path.join(getattr(folder_paths, "models_dir", "models"), "insightface")
        app = insightface.app.FaceAnalysis(
            name=pack,
            root=root,
            allowed_modules=["detection", "recognition"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        _REC_CACHE[pack] = app
        return app
    except Exception:
        _REC_CACHE[pack] = None
        return None


def _crop_face_u8(bgr_u8: np.ndarray, box, pad_factor: float = 1.25, out_size: int = 96) -> np.ndarray:
    import cv2

    H, W = bgr_u8.shape[:2]
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    side = max(x1 - x0, y1 - y0, 8.0) * pad_factor
    side = min(side, float(min(W, H)))
    xa = int(round(max(0.0, min(cx - side * 0.5, W - side))))
    ya = int(round(max(0.0, min(cy - side * 0.5, H - side))))
    xb = int(round(min(W, xa + side)))
    yb = int(round(min(H, ya + side)))
    crop = bgr_u8[ya:yb, xa:xb]
    if crop.size == 0:
        crop = bgr_u8
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def _visual_face_feat(bgr_u8: np.ndarray, box) -> np.ndarray:
    """Tight face+hair descriptor (minimizes background bleed across cuts/lighting)."""
    import cv2

    # Tight crop around face + top hair (pad_factor=1.18) so background color does not dominate
    crop = _crop_face_u8(bgr_u8, box, pad_factor=1.18, out_size=48)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    a_hist = cv2.calcHist([lab], [1], None, [12], [0, 256]).flatten()
    b_hist = cv2.calcHist([lab], [2], None, [12], [0, 256]).flatten()
    hist = np.concatenate([h_hist, s_hist, a_hist, b_hist]).astype(np.float32)
    hist /= max(float(np.linalg.norm(hist)), 1e-6)

    small = cv2.resize(lab, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
    small -= small.mean()
    small /= max(float(np.linalg.norm(small)), 1e-6)

    feat = np.concatenate([hist * 0.70, small * 0.70]).astype(np.float32)
    n = float(np.linalg.norm(feat))
    return feat / n if n > 1e-6 else feat


def _embed_boxes_on_bgr(bgr_u8: np.ndarray, boxes: list, face_app) -> list[dict]:
    import cv2

    arc_cands = []
    if face_app is not None and boxes:
        try:
            for f in face_app.get(bgr_u8):
                emb = getattr(f, "normed_embedding", None)
                if emb is not None:
                    arc_cands.append((f.bbox.tolist(), np.asarray(emb, dtype=np.float32)))
        except Exception:
            arc_cands = []

    out = []
    for b in boxes:
        arc_emb = None
        if arc_cands:
            best_iou, best_e = 0.25, None
            for ab, ae in arc_cands:
                v = _iou_box(b, ab)
                if v > best_iou:
                    best_iou, best_e = v, ae
            arc_emb = best_e
        vis_emb = _visual_face_feat(bgr_u8, b)
        crop = _crop_face_u8(bgr_u8, b, pad_factor=1.15, out_size=64)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        out.append({"box": b, "arc": arc_emb, "vis": vis_emb, "sharp": sharp})
    return out


def _face_feat_sim(item_a: dict, item_b: dict) -> tuple[float, str]:
    if item_a.get("arc") is not None and item_b.get("arc") is not None:
        return float(np.dot(item_a["arc"], item_b["arc"])), "arc"
    return float(np.dot(item_a["vis"], item_b["vis"])), "vis"


def _unit_avg(vecs: list[np.ndarray]) -> np.ndarray:
    a = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-6 else a


def _scan_faces_worker(params: dict) -> dict:
    """Scan ALL frames of the video (regardless of trim range) and cluster distinct faces."""
    import cv2

    node_id = str(params.get("node_id") or "")
    video_path = _resolve_video_path(params.get("video_path") or "")
    detector_name = str(params.get("face_detector") or _default_detector("face", "face_yolov8m.pt"))
    conf = float(params.get("confidence") or 0.35)
    trim_start = float(params.get("trim_start", 0.0))
    trim_end = float(params.get("trim_end", 1.0))
    range_mode = str(params.get("range_mode") or "all")

    def _emit_scan(stage: str, prog: float):
        try:
            from server import PromptServer

            PromptServer.instance.send_sync(
                "h3_refiner/scan_progress",
                {"node_id": node_id, "stage": stage, "progress": float(max(0.0, min(1.0, prog)))},
            )
        except Exception:
            pass

    _emit_scan("Loading face detector...", 0.05)
    det_model = _load_detector(detector_name)
    face_app = _try_get_face_app()

    if not video_path or not os.path.isfile(video_path):
        raise ValueError("No video selected. Drop a video or click Browse in the node UI first.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {os.path.basename(video_path)}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0.0:
        fps = 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    max_samples = 180
    if total_frames > 0:
        step = max(1, total_frames // max_samples)
        sample_indices = list(range(0, total_frames, step))
        if (total_frames - 1) not in sample_indices:
            sample_indices.append(total_frames - 1)
    else:
        step = 2
        sample_indices = None

    clusters: list[dict] = []
    ARC_THR = 0.38
    VIS_THR = 0.82

    def _process_frame(frame_idx: int, bgr: np.ndarray):
        nonlocal W, H
        if W == 0 or H == 0:
            H, W = bgr.shape[:2]
        res = det_model.predict(bgr, conf=conf, verbose=False)[0]
        if not len(res.boxes):
            return
        boxes = [[float(v) for v in q] for q in res.boxes.xyxy.tolist()]
        feats = _embed_boxes_on_bgr(bgr, boxes, face_app)

        pairs = []
        for fi, ft in enumerate(feats):
            for ci, cl in enumerate(clusters):
                sim, mode = _face_feat_sim(ft, cl["proto"])
                thr = ARC_THR if mode == "arc" else VIS_THR
                if sim >= thr:
                    pairs.append((sim, fi, ci))
        pairs.sort(key=lambda x: -x[0])

        used_f, used_c = set(), set()
        for _sim, fi, ci in pairs:
            if fi in used_f or ci in used_c:
                continue
            used_f.add(fi)
            used_c.add(ci)
            ft = feats[fi]
            cl = clusters[ci]
            box = ft["box"]
            norm_b = [box[0] / max(W, 1), box[1] / max(H, 1), box[2] / max(W, 1), box[3] / max(H, 1)]
            cl["frames"].append(frame_idx)
            cl["samples"].append((int(frame_idx), norm_b))
            if ft["arc"] is not None:
                cl["arc_list"].append(ft["arc"])
                cl["proto"]["arc"] = _unit_avg(cl["arc_list"])
            cl["vis_list"].append(ft["vis"])
            cl["proto"]["vis"] = _unit_avg(cl["vis_list"])
            bh = max(1.0, box[3] - box[1])
            q_score = (ft["sharp"] ** 0.35) * bh
            if q_score > cl["best_score"]:
                cl["best_score"] = q_score
                cl["best_frame"] = frame_idx
                cl["best_box"] = box
                cl["best_bgr_thumb"] = _crop_face_u8(bgr, box, pad_factor=1.5, out_size=96)

        for fi, ft in enumerate(feats):
            if fi in used_f:
                continue
            box = ft["box"]
            norm_b = [box[0] / max(W, 1), box[1] / max(H, 1), box[2] / max(W, 1), box[3] / max(H, 1)]
            bh = max(1.0, box[3] - box[1])
            q_score = (ft["sharp"] ** 0.35) * bh
            clusters.append(
                {
                    "proto": {"arc": ft["arc"], "vis": ft["vis"]},
                    "arc_list": [ft["arc"]] if ft["arc"] is not None else [],
                    "vis_list": [ft["vis"]],
                    "frames": [frame_idx],
                    "samples": [(int(frame_idx), norm_b)],
                    "best_score": q_score,
                    "best_frame": frame_idx,
                    "best_box": box,
                    "best_bgr_thumb": _crop_face_u8(bgr, box, pad_factor=1.5, out_size=96),
                }
            )

    scanned_count = 0
    try:
        if sample_indices is not None:
            n_tot = len(sample_indices)
            next_pos = 0
            for si, fi in enumerate(sample_indices):
                if si % 8 == 0:
                    _emit_scan(f"Scanning faces ({si}/{n_tot})...", 0.1 + 0.8 * (si / max(1, n_tot)))
                skip = fi - next_pos
                if skip < 0 or skip > 12:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    next_pos = fi
                elif skip > 0:
                    for _ in range(skip):
                        if not cap.grab():
                            break
                        next_pos += 1
                ok, bgr = cap.read()
                next_pos += 1
                if not ok or bgr is None:
                    continue
                _process_frame(fi, bgr)
                scanned_count += 1
        else:
            fi = 0
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if fi % step == 0:
                    _process_frame(fi, bgr)
                    scanned_count += 1
                fi += 1
            total_frames = fi
    finally:
        if cap is not None:
            cap.release()

    if len(clusters) > 1:
        strong = [c for c in clusters if len(c["frames"]) >= 2]
        if strong:
            clusters = strong

    clusters.sort(key=lambda c: (-len(c["frames"]), -(c["best_box"][3] - c["best_box"][1])))
    clusters = clusters[:8]

    s_idx = 0 if range_mode != "trim" else max(0, int(round(total_frames * trim_start)))
    e_idx = total_frames if range_mode != "trim" else max(s_idx + 1, int(round(total_frames * trim_end)))

    scan_id = f"scan_{int(time.time() * 1000)}"
    cached_clusters = {}
    faces_out = []

    for idx, cl in enumerate(clusters):
        cid = f"face_{idx + 1}"
        f_first = int(min(cl["frames"]))
        f_last = int(max(cl["frames"]))
        in_range = any(s_idx <= f < e_idx for f in cl["frames"])
        ok_enc, buf = cv2.imencode(".jpg", cl["best_bgr_thumb"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        thumb_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""
        bx = cl["best_box"]
        norm_box = [bx[0] / max(W, 1), bx[1] / max(H, 1), bx[2] / max(W, 1), bx[3] / max(H, 1)]

        cached_clusters[cid] = {
            "arc": cl["proto"]["arc"],
            "vis": cl["proto"]["vis"],
            "best_frame": int(cl["best_frame"]),
            "norm_box": norm_box,
            "samples": cl["samples"],
        }
        faces_out.append(
            {
                "id": cid,
                "label": f"#{idx + 1}",
                "thumb": thumb_b64,
                "count": len(cl["frames"]),
                "total_scanned": max(1, scanned_count),
                "first_frame": f_first,
                "last_frame": f_last,
                "first_sec": round(f_first / max(fps, 1e-6), 2),
                "last_sec": round(f_last / max(fps, 1e-6), 2),
                "best_frame": int(cl["best_frame"]),
                "norm_box": norm_box,
                "in_range": bool(in_range),
            }
        )

    if len(_FACE_SCAN_CACHE) >= 8:
        oldest = next(iter(_FACE_SCAN_CACHE))
        _FACE_SCAN_CACHE.pop(oldest, None)
    _FACE_SCAN_CACHE[scan_id] = {"clusters": cached_clusters, "total_frames": total_frames}

    _emit_scan(f"Found {len(faces_out)} face(s)", 1.0)
    return {
        "scan_id": scan_id,
        "total_frames": int(total_frames),
        "scanned": int(scanned_count),
        "fps": float(fps),
        "faces": faces_out,
    }


def _resolve_target_face_context(target_face: dict, full_images: torch.Tensor, face_app):
    """Return (target_anchor, other_anchors, target_samples) for robust relative target tracking."""
    if not isinstance(target_face, dict):
        return None, [], []
    cid = str(target_face.get("id") or "")
    if not cid or cid == "auto":
        return None, [], []

    scan_id = str(target_face.get("scan_id") or "")
    if scan_id and scan_id in _FACE_SCAN_CACHE:
        clusters = _FACE_SCAN_CACHE[scan_id].get("clusters", {})
        cl = clusters.get(cid)
        if cl is not None and (cl.get("arc") is not None or cl.get("vis") is not None):
            target_anchor = {"arc": cl.get("arc"), "vis": cl.get("vis")}
            others = [
                {"arc": v.get("arc"), "vis": v.get("vis")}
                for k, v in clusters.items()
                if k != cid and (v.get("arc") is not None or v.get("vis") is not None)
            ]
            return target_anchor, others, list(cl.get("samples") or [])

    # Persistent fallback after ComfyUI restart: re-embed from saved best_frame & norm_box on full_images
    bf = target_face.get("best_frame")
    nb = target_face.get("norm_box")
    if (
        bf is not None
        and isinstance(nb, (list, tuple))
        and len(nb) == 4
        and full_images is not None
        and int(full_images.shape[0]) > 0
    ):
        fi = max(0, min(int(bf), int(full_images.shape[0]) - 1))
        bgr = _to_bgr_u8(full_images[fi])
        H, W = bgr.shape[:2]
        box = [float(nb[0]) * W, float(nb[1]) * H, float(nb[2]) * W, float(nb[3]) * H]
        feats = _embed_boxes_on_bgr(bgr, [box], face_app)
        if feats:
            return {"arc": feats[0]["arc"], "vis": feats[0]["vis"]}, [], [(fi, list(nb))]

    return None, [], []


def _track_target_face(
    work_images: torch.Tensor,
    all_boxes: list,
    target_anchor: dict,
    other_anchors: list,
    target_samples: list,
    s_idx: int,
    face_app,
) -> list:
    """Track the user-selected target face reliably even across multi-person scenes,
    different lighting/ranges, and small/distant openings.

    Strategy:
    1) Map any known scanned sample inside [s_idx, s_idx + B) directly to detected boxes as high-confidence seeds.
    2) If no direct sample falls inside the trim range, probe frames across the range using
       relative scoring against rival face clusters (target_sim vs max_other_sim) to find the best seed.
    3) Propagate forward & backward from seeds by spatial continuity, resolving multi-face conflicts
       with relative identity comparison.
    """
    B, H, W, _ = work_images.shape
    chosen = [None] * B

    def _box_center_dist(a, b) -> float:
        ax, ay = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
        bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    def _score_candidate(ft: dict) -> tuple[float, float, str]:
        """Returns (target_sim, margin_vs_others, mode)."""
        t_sim, mode = _face_feat_sim(ft, target_anchor)
        if not other_anchors:
            return t_sim, 1.0, mode
        best_other = -1.0
        for oa in other_anchors:
            osim, omode = _face_feat_sim(ft, oa)
            if omode == mode:
                best_other = max(best_other, osim)
        margin = t_sim - best_other if best_other > -0.9 else 0.5
        return t_sim, margin, mode

    def _is_target_candidate(ft: dict, strict: bool = False) -> bool:
        """Verify candidate belongs to target_anchor and NOT to one of other_anchors."""
        t_sim, margin, mode = _score_candidate(ft)
        min_floor = (0.20 if strict else 0.14) if mode == "arc" else (0.50 if strict else 0.38)
        if t_sim < min_floor:
            return False
        if other_anchors:
            # Reject if another person's cluster matches this face better than the target
            req_margin = 0.01 if strict else -0.015
            if margin < req_margin:
                return False
        return True

    # 1. Direct in-range seeds from full-video scan (filtered against other_anchors to prevent cross-person bleed)
    seeds: dict[int, list] = {}
    for src_f, nb in target_samples or []:
        li = int(src_f) - int(s_idx)
        if 0 <= li < B and all_boxes[li]:
            sbox = [float(nb[0]) * W, float(nb[1]) * H, float(nb[2]) * W, float(nb[3]) * H]
            best_b = max(all_boxes[li], key=lambda q: _iou_box(q, sbox))
            if _iou_box(best_b, sbox) > 0.15 or _box_center_dist(best_b, sbox) < max(sbox[3] - sbox[1], 16.0) * 0.8:
                if other_anchors:
                    bgr = _to_bgr_u8(work_images[li])
                    feats = _embed_boxes_on_bgr(bgr, [best_b], face_app)
                    if not feats or not _is_target_candidate(feats[0], strict=False):
                        continue
                seeds[li] = best_b

    # 2. If no direct scan sample landed inside [s_idx, s_idx + B), probe frames for the best match
    if not seeds:
        usable = [i for i in range(B) if all_boxes[i]]
        if not usable:
            return chosen
        step = max(1, len(usable) // 24)
        best_seed = None  # (rank_score, frame_i, box)
        for i in usable[::step]:
            bgr = _to_bgr_u8(work_images[i])
            feats = _embed_boxes_on_bgr(bgr, all_boxes[i], face_app)
            for ft in feats:
                if _is_target_candidate(ft, strict=True):
                    t_sim, margin, _mode = _score_candidate(ft)
                    rscore = t_sim + (0.5 * margin if other_anchors else 0.0)
                    if best_seed is None or rscore > best_seed[0]:
                        best_seed = (rscore, i, ft["box"])
        if best_seed is not None:
            seeds[best_seed[1]] = best_seed[2]

    if not seeds:
        return chosen

    # Helper to pick box on frame i given previous target position `last`
    def _resolve_step(i: int, last_state, gap: int):
        boxes = all_boxes[i]
        if not boxes:
            return None
        if i in seeds:
            return seeds[i]
        reach = (1.1 + min(0.08 * max(gap - 1, 0), 0.55)) * max(last_state[2], 1.0)
        near = [
            q for q in boxes
            if ((((q[0] + q[2]) * 0.5 - last_state[0]) ** 2 + ((q[1] + q[3]) * 0.5 - last_state[1]) ** 2) ** 0.5) <= reach
        ]
        if not near:
            return None

        # When multiple distinct faces exist in the video (other_anchors), ALWAYS verify identity
        # (even if len(near) == 1) so a shot cut to person #2 NEVER gets accepted as person #1!
        if other_anchors:
            bgr = _to_bgr_u8(work_images[i])
            feats = _embed_boxes_on_bgr(bgr, near, face_app)
            strict_check = (gap >= 3)
            valid_feats = [ft for ft in feats if _is_target_candidate(ft, strict=strict_check)]
            if not valid_feats:
                return None
            if len(valid_feats) == 1:
                return valid_feats[0]["box"]
            best_ft = max(valid_feats, key=lambda ft: _score_candidate(ft)[0] + 0.5 * _score_candidate(ft)[1])
            return best_ft["box"]

        if len(near) == 1:
            return near[0]

        ranked = sorted(
            near,
            key=lambda q: (
                (((q[0] + q[2]) * 0.5 - last_state[0]) ** 2 + ((q[1] + q[3]) * 0.5 - last_state[1]) ** 2) ** 0.5
                + abs((q[3] - q[1]) - last_state[2]) * 1.8
            ),
        )
        return ranked[0]

    # 3. Forward pass starting from earliest seed
    first_seed = min(seeds.keys())
    last = None
    last_i = -1
    for i in range(first_seed, B):
        if i in seeds:
            b = seeds[i]
        elif last is not None:
            b = _resolve_step(i, last, i - last_i)
        else:
            b = None
        if b is not None:
            chosen[i] = b
            last = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, max(b[3] - b[1], 1.0))
            last_i = i

    # 4. Backward continuity backfill before earliest seed
    if first_seed > 0 and chosen[first_seed] is not None:
        b0 = chosen[first_seed]
        prev = ((b0[0] + b0[2]) * 0.5, (b0[1] + b0[3]) * 0.5, max(b0[3] - b0[1], 1.0))
        prev_i = first_seed
        for i in range(first_seed - 1, -1, -1):
            b = _resolve_step(i, prev, prev_i - i)
            if b is not None:
                chosen[i] = b
                prev = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, max(b[3] - b[1], 1.0))
                prev_i = i

    return chosen


def _track_single_face(all_boxes: list) -> list:
    B = len(all_boxes)
    chosen = [None] * B
    last = None
    last_i = -1
    for i in range(B):
        boxes = all_boxes[i]
        if not boxes:
            continue
        if last is None:
            b = max(boxes, key=lambda q: q[3] - q[1])
        else:
            gap = i - last_i
            reach = (0.85 + min(0.06 * max(gap - 1, 0), 0.35)) * max(last[2], 1.0)
            cands = [
                q for q in boxes
                if ((((q[0] + q[2]) * 0.5 - last[0]) ** 2 + ((q[1] + q[3]) * 0.5 - last[1]) ** 2) ** 0.5) <= reach
            ]
            if not cands:
                if len(boxes) == 1:
                    cands = boxes
                else:
                    continue
            b = min(
                cands,
                key=lambda q: (
                    (((q[0] + q[2]) * 0.5 - last[0]) ** 2 + ((q[1] + q[3]) * 0.5 - last[1]) ** 2) ** 0.5
                    + abs((q[3] - q[1]) - last[2]) * 2.0
                ),
            )
        chosen[i] = b
        last = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, max(b[3] - b[1], 1.0))
        last_i = i
    return chosen


def _filter_hands_for_target_face(
    hand_boxes: list,
    target_face_seq: list,
    all_face_boxes: list,
    grace_frames: int = 1,
) -> tuple[list, int, int]:
    """Filter detected hands to those belonging to the selected target person:
    1) Frame-level gating: skip frames where the target face is absent (outside ±grace_frames),
       preventing shot-cut hands of other people (#2, etc.) from being refined.
    2) Spatial gating: keep hands within the target person's body/arm reach and closer to
       the target's torso than to any other detected face on the same frame.
    Returns (filtered_hand_boxes, kept_count, total_count).
    """
    B = len(hand_boxes)
    filtered = [[] for _ in range(B)]
    total_cnt = 0
    kept_cnt = 0

    def _torso_dist(hbox, fbox) -> float:
        hcx = (hbox[0] + hbox[2]) * 0.5
        hcy = (hbox[1] + hbox[3]) * 0.5
        fcx = (fbox[0] + fbox[2]) * 0.5
        fcy = (fbox[1] + fbox[3]) * 0.5
        fh = max(float(fbox[3]) - float(fbox[1]), 12.0)
        # Upper torso / natural hand-zone center sits ~2.0 face heights below face center
        dx = (hcx - fcx) / fh
        dy = (hcy - (fcy + 2.0 * fh)) / (fh * 1.6)
        return (dx * dx + dy * dy) ** 0.5

    for i in range(B):
        hboxes = hand_boxes[i]
        if not hboxes:
            continue
        total_cnt += len(hboxes)

        # Find target face on frame i or within ±grace_frames (handles brief blinks/turns)
        tf = target_face_seq[i] if i < len(target_face_seq) else None
        if tf is None and grace_frames > 0:
            for d in range(1, grace_frames + 1):
                if i - d >= 0 and target_face_seq[i - d] is not None:
                    tf = target_face_seq[i - d]
                    break
                if i + d < B and target_face_seq[i + d] is not None:
                    tf = target_face_seq[i + d]
                    break
        if tf is None:
            # Target person is not present in this shot -> skip all hands on this frame
            continue

        fcx = (tf[0] + tf[2]) * 0.5
        fcy = (tf[1] + tf[3]) * 0.5
        fh = max(float(tf[3]) - float(tf[1]), 12.0)

        other_faces = []
        if all_face_boxes and i < len(all_face_boxes):
            for fb in all_face_boxes[i]:
                if _iou_box(fb, tf) < 0.25:
                    other_faces.append(fb)

        cands = []
        for hb in hboxes:
            hcx = (hb[0] + hb[2]) * 0.5
            hcy = (hb[1] + hb[3]) * 0.5
            h_sz = _box_size(hb, "hand")
            # Reject physically oversized detections (e.g. foreground passerby arm/hand or full-body false positive)
            if h_sz > fh * 2.1:
                continue
            # Plausible arm-reach envelope around target face (keeps lap/lowered hands, rejects shins/feet)
            if abs(hcx - fcx) > 4.5 * fh:
                continue
            if hcy < fcy - 2.8 * fh or hcy > fcy + 6.5 * fh:
                continue
            d_target = _torso_dist(hb, tf)
            if other_faces:
                d_other = min(_torso_dist(hb, of) for of in other_faces)
                if d_other < d_target * 0.92:
                    continue
            cands.append((d_target, hb))

        # Keep at most 2 hands closest to the target person
        cands.sort(key=lambda x: x[0])
        chosen_h = [hb for _, hb in cands[:2]]
        filtered[i] = chosen_h
        kept_cnt += len(chosen_h)

    return filtered, kept_cnt, total_cnt


def _track_dual_hands(all_boxes: list, face_seq: list | None = None) -> list[list]:
    """Track up to 2 independent hands (Hand 1 = viewer-left, Hand 2 = viewer-right)
    with face-midline side affinity so tracks don't swap across the torso mid-clip.
    """
    B = len(all_boxes)
    tracks = [[None] * B, [None] * B]
    last = [None, None]
    last_i = [-1, -1]

    def _side_of(box, mid_x):
        if mid_x is None:
            return None
        cx = (box[0] + box[2]) * 0.5
        return 0 if cx <= mid_x else 1

    for i in range(B):
        boxes = list(all_boxes[i])
        if not boxes:
            continue
        boxes.sort(key=lambda q: (q[0] + q[2]) * 0.5)

        mid_x = None
        face_h = 0.0
        if face_seq is not None and i < len(face_seq) and face_seq[i] is not None:
            fb = face_seq[i]
            mid_x = (fb[0] + fb[2]) * 0.5
            face_h = max(float(fb[3]) - float(fb[1]), 12.0)

        active_tracks = [t for t in (0, 1) if last[t] is not None]
        used_boxes = set()

        pairs = []
        for t in active_tracks:
            gap = i - last_i[t]
            reach = (2.2 + min(0.15 * max(gap - 1, 0), 0.9)) * max(last[t][2], 1.0)
            for bi, b in enumerate(boxes):
                cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
                b_sz = _box_size(b, "hand")
                # Reject huge size mismatch (e.g. foreground passerby hijacking background person's hand)
                if face_h > 0.0 and b_sz > face_h * 2.1:
                    continue
                sz_ratio = max(b_sz, last[t][2]) / max(min(b_sz, last[t][2]), 4.0)
                if sz_ratio > 2.2:
                    continue
                d = ((cx - last[t][0]) ** 2 + (cy - last[t][1]) ** 2) ** 0.5
                if d <= reach:
                    cost = d + abs(b_sz - last[t][2]) * 0.8
                    # Mild side-consistency penalty when face midline is known so left/right don't swap
                    if mid_x is not None:
                        b_side = _side_of(b, mid_x)
                        if b_side is not None and b_side != t:
                            cost += max(face_h * 0.65, last[t][2] * 0.9)
                    pairs.append((cost, t, bi))
        pairs.sort(key=lambda x: x[0])

        assigned_tracks = set()
        for _cost, t, bi in pairs:
            if t in assigned_tracks or bi in used_boxes:
                continue
            b = boxes[bi]
            tracks[t][i] = b
            last[t] = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, _box_size(b, "hand"))
            last_i[t] = i
            assigned_tracks.add(t)
            used_boxes.add(bi)

        for bi, b in enumerate(boxes):
            if bi in used_boxes:
                continue
            if face_h > 0.0 and _box_size(b, "hand") > face_h * 2.1:
                continue
            pref_side = _side_of(b, mid_x)
            cand_order = [pref_side, 1 - pref_side] if pref_side in (0, 1) else [0, 1]
            free_t = next((t for t in cand_order if t not in assigned_tracks and last[t] is None), None)
            if free_t is None:
                # Re-acquire a track that has been absent for > 10 frames (prefer matching side)
                free_t = next((t for t in cand_order if t not in assigned_tracks and (i - last_i[t]) > 10), None)
            if free_t is not None:
                tracks[free_t][i] = b
                last[free_t] = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, _box_size(b, "hand"))
                last_i[free_t] = i
                assigned_tracks.add(free_t)
                used_boxes.add(bi)

    return [tr for tr in tracks if sum(1 for x in tr if x is not None) >= 2]


def _detect_clip(images: torch.Tensor, detector_name: str, conf: float):
    model = _load_detector(detector_name)
    B = int(images.shape[0])
    all_boxes, all_confs = [], []
    for i in range(B):
        mm.throw_exception_if_processing_interrupted()
        bgr = _to_bgr_u8(images[i])
        res = model.predict(bgr, conf=conf, verbose=False)[0]
        if len(res.boxes):
            bx = [[float(v) for v in q] for q in res.boxes.xyxy.tolist()]
            cf = getattr(res.boxes, "conf", None)
            cfs = [float(c) for c in cf.tolist()] if cf is not None else [1.0] * len(bx)
            all_boxes.append(bx)
            all_confs.append(cfs)
        else:
            all_boxes.append([])
            all_confs.append([])
    return all_boxes, all_confs


def _detect_scene_cuts(images: torch.Tensor, min_gap: int = 6) -> list[int]:
    """Detect hard scene/shot cuts in [B, H, W, 3] video frames (returns sorted list of cut-start frame indices)."""
    B = int(images.shape[0])
    if B < 6:
        return []
    small = F.interpolate(
        images[..., :3].float().movedim(-1, 1),
        size=(36, 64),
        mode="area",
    )
    diffs = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy()

    flat = (small.clamp(0, 1) * 15.999).long().view(B, 3, -1).cpu().numpy()
    hists = np.zeros((B, 48), dtype=np.float32)
    for c in range(3):
        for i in range(B):
            hists[i, c * 16 : (c + 1) * 16] = np.bincount(flat[i, c], minlength=16)
    hists /= float(36 * 64)
    hdiffs = np.abs(hists[1:] - hists[:-1]).sum(axis=1)

    cuts: list[int] = []
    for i in range(len(diffs)):
        lo = max(0, i - 6)
        hi = min(len(diffs), i + 7)
        nbr = np.concatenate([diffs[lo:i], diffs[i + 1 : hi]])
        med = float(np.median(nbr)) if len(nbr) > 0 else 0.0
        d = float(diffs[i])
        hd = float(hdiffs[i])
        is_cut = (
            (d > 0.22 and hd > 0.45)
            or (d > 0.13 and hd > 0.65 and d > med * 3.0)
            or (d > 0.16 and hd > 0.40 and d > med * 3.5)
        )
        if is_cut:
            frame_idx = i + 1
            if not cuts or (frame_idx - cuts[-1]) >= min_gap:
                cuts.append(frame_idx)
    return cuts


def _cuts_to_segments(total_frames: int, cuts: list[int] | None, min_len: int = 1) -> list[tuple[int, int]]:
    """Convert sorted cut indices into contiguous [start, end) segments."""
    B = int(total_frames)
    if B <= 0:
        return []
    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < B})
    pts = [0] + valid_cuts + [B]
    segs = [(pts[k], pts[k + 1]) for k in range(len(pts) - 1) if pts[k + 1] > pts[k]]
    if min_len <= 1 or len(segs) <= 1:
        return segs
    merged: list[tuple[int, int]] = []
    for a, b in segs:
        if merged and (b - a) < min_len:
            pa, _pb = merged[-1]
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_len:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)
    return merged


def _build_track_dict(images: torch.Tensor, raw_boxes_per_frame: list, target_type: str,
                      crop_factor: float, canvas_size_opt: str, smooth_w: int, size_smooth_w: int,
                      scene_cuts: list[int] | None = None):
    B, H, W, _ = images.shape
    raw_cx_in = np.zeros(B)
    raw_cy_in = np.zeros(B)
    raw_sz_in = np.zeros(B)
    bw_arr = np.zeros(B)
    bh_arr = np.zeros(B)
    valid = np.zeros(B, dtype=bool)

    for i, b in enumerate(raw_boxes_per_frame):
        if b is None:
            continue
        raw_cx_in[i] = (b[0] + b[2]) * 0.5
        raw_cy_in[i] = (b[1] + b[3]) * 0.5
        raw_sz_in[i] = _box_size(b, target_type)
        bw_arr[i] = max(b[2] - b[0], 1.0)
        bh_arr[i] = max(b[3] - b[1], 1.0)
        valid[i] = True

    if int(valid.sum()) < 2:
        return None

    # Combine explicit scene cuts with abrupt box-jump cuts so smoothing never bleeds across shot cuts
    cut_set = {int(c) for c in (scene_cuts or []) if 0 < int(c) < B}
    if target_type != "hand":
        prev_v = -1
        for i in range(B):
            if not valid[i]:
                continue
            if prev_v >= 0 and (i - prev_v) <= 4:
                dist = ((raw_cx_in[i] - raw_cx_in[prev_v]) ** 2 + (raw_cy_in[i] - raw_cy_in[prev_v]) ** 2) ** 0.5
                sz_min = max(min(raw_sz_in[i], raw_sz_in[prev_v]), 8.0)
                sz_ratio = max(raw_sz_in[i], raw_sz_in[prev_v]) / sz_min
                if dist > sz_min * 1.35 or sz_ratio > 1.70:
                    cut_set.add(i)
            prev_v = i
    eff_cuts = sorted(cut_set)
    shot_segs = _cuts_to_segments(B, eff_cuts, min_len=1)

    # Global fallback interpolation for empty segments (kept masked out via weights=0.0)
    cx = _interp_gaps(raw_cx_in, valid)
    cy = _interp_gaps(raw_cy_in, valid)
    sz = _interp_gaps(raw_sz_in, valid)
    tight_cx = cx.copy()
    tight_cy = cy.copy()
    tight_bw = _interp_gaps(bw_arr, valid)
    tight_bh = _interp_gaps(bh_arr, valid)

    if target_type == "hand":
        # Reject transient size-outlier spikes within each shot (e.g. foreground passerby / full-body false detection)
        for sa, sb in shot_segs:
            det_local = np.nonzero(valid[sa:sb])[0] + sa
            if len(det_local) >= 5:
                med_sz = float(np.median(raw_sz_in[det_local]))
                if med_sz > 1.0:
                    for idx_v in det_local:
                        if raw_sz_in[idx_v] > med_sz * 1.85 or raw_sz_in[idx_v] < med_sz * 0.35:
                            valid[idx_v] = False
        if int(valid.sum()) < 2:
            return None

        # Segment hand trajectory across BOTH scene cuts and long detection gaps (> 8 frames)
        hand_segs: list[tuple[int, int]] = []
        for sa, sb in shot_segs:
            det_local = np.nonzero(valid[sa:sb])[0] + sa
            if len(det_local) <= 1:
                hand_segs.append((sa, sb))
                continue
            sub_a = sa
            for k in range(len(det_local) - 1):
                if (det_local[k + 1] - det_local[k]) > 8:
                    mid = int((det_local[k] + det_local[k + 1]) // 2)
                    hand_segs.append((sub_a, mid))
                    sub_a = mid
            hand_segs.append((sub_a, sb))

        for a, b in hand_segs:
            if valid[a:b].any():
                seg_cx = _interp_gaps(raw_cx_in[a:b], valid[a:b])
                seg_cy = _interp_gaps(raw_cy_in[a:b], valid[a:b])
                seg_sz = _interp_gaps(raw_sz_in[a:b], valid[a:b])
                tight_cx[a:b] = seg_cx
                tight_cy[a:b] = seg_cy
                tight_bw[a:b] = _interp_gaps(bw_arr[a:b], valid[a:b])
                tight_bh[a:b] = _interp_gaps(bh_arr[a:b], valid[a:b])
                cx[a:b] = _smooth(seg_cx, smooth_w, "savgol")
                cy[a:b] = _smooth(seg_cy, smooth_w, "savgol")
                sz[a:b] = _smooth(seg_sz, size_smooth_w, "savgol")
    else:
        # Face trajectory: interpolate & smooth strictly inside each shot segment (never across scene cuts!)
        for a, b in shot_segs:
            if valid[a:b].any():
                seg_cx = _interp_gaps(raw_cx_in[a:b], valid[a:b])
                seg_cy = _interp_gaps(raw_cy_in[a:b], valid[a:b])
                seg_sz = _interp_gaps(raw_sz_in[a:b], valid[a:b])
                seg_bw = _interp_gaps(bw_arr[a:b], valid[a:b])
                seg_bh = _interp_gaps(bh_arr[a:b], valid[a:b])
                tight_cx[a:b] = _smooth(seg_cx, 3)
                tight_cy[a:b] = _smooth(seg_cy, 3)
                tight_bw[a:b] = _smooth(seg_bw, 5)
                tight_bh[a:b] = _smooth(seg_bh, 5)
                cx[a:b] = _smooth(seg_cx, smooth_w, "savgol")
                cy[a:b] = _smooth(seg_cy, smooth_w, "savgol")
                sz[a:b] = _smooth(seg_sz, size_smooth_w, "savgol")

    if canvas_size_opt == "512":
        cw = ch = 512
    elif canvas_size_opt == "768":
        cw = ch = 768
    else:
        need = float(min(sz.max() * crop_factor, min(W, H)))
        snapped = int(np.ceil(need / 32.0) * 32)
        cw = ch = max(512, min(snapped, 768))

    boxes = []
    crops = torch.zeros((B, ch, cw, 3), dtype=images.dtype)
    target_rects = []
    for i in range(B):
        bh = min(float(sz[i] * crop_factor), float(min(W, H)))
        bw = bh
        x = min(max(cx[i] - bw * 0.5, 0.0), max(0.0, W - bw))
        y = min(max(cy[i] - bh * 0.5, 0.0), max(0.0, H - bh))
        box = (float(x), float(y), float(bw), float(bh))
        boxes.append(box)
        crops[i : i + 1] = _affine_crop(images[i : i + 1], box, cw, ch).to(crops.dtype)

        tcx_can = (float(tight_cx[i]) - x) / max(bw, 1e-6) * float(cw)
        tcy_can = (float(tight_cy[i]) - y) / max(bh, 1e-6) * float(ch)
        tbw_can = float(tight_bw[i]) / max(bw, 1e-6) * float(cw)
        tbh_can = float(tight_bh[i]) / max(bh, 1e-6) * float(ch)
        target_rects.append((tcx_can - tbw_can * 0.5, tcy_can - tbh_can * 0.5, tbw_can, tbh_can))

    if target_type == "hand":
        bridged = np.zeros(B, dtype=bool)
        weights = np.zeros(B, dtype=np.float64)
        for sa, sb in shot_segs:
            seg_v = valid[sa:sb].copy()
            seg_len = sb - sa
            if not seg_v.any():
                continue
            # Remove isolated 1-frame false positives within this shot
            clean_v = seg_v.copy()
            for j in range(seg_len):
                if clean_v[j]:
                    lo = max(0, j - 4)
                    hi = min(seg_len, j + 5)
                    if int(seg_v[lo:hi].sum()) <= 1:
                        clean_v[j] = False
            # Bridge only very short 1-2 frame motion-blur dropouts inside this shot
            # (keeps foreground passerby occlusions strictly unstitched at weight=0.0)
            seg_b = clean_v.copy()
            det_idx = np.nonzero(clean_v)[0]
            if len(det_idx) >= 2:
                for a, b in zip(det_idx[:-1], det_idx[1:]):
                    if 1 < (b - a) <= 3:
                        seg_b[a : b + 1] = True
            if len(det_idx) > 0:
                if 0 < det_idx[0] <= 2:
                    seg_b[: det_idx[0]] = True
                if 0 < (seg_len - 1 - det_idx[-1]) <= 2:
                    seg_b[det_idx[-1] + 1 :] = True

            bridged[sa:sb] = seg_b
            seg_w = np.where(seg_b, 1.0, 0.0).astype(np.float64)
            for j in range(seg_len):
                if seg_b[j]:
                    prev_ok = j > 0 and seg_b[j - 1]
                    next_ok = j + 1 < seg_len and seg_b[j + 1]
                    if (j > 0 and not prev_ok) or (j + 1 < seg_len and not next_ok):
                        seg_w[j] = 0.75
            weights[sa:sb] = seg_w
        valid = bridged
    else:
        # Face weights: bridge only 1-2f blink/blur dropouts; keep occluded frames strictly 0.0
        # so foreground passerby crossing in front of the subject never gets face-stitched
        bridged_f = np.zeros(B, dtype=bool)
        weights = np.zeros(B, dtype=np.float64)
        for sa, sb in shot_segs:
            seg_v = valid[sa:sb].copy()
            seg_len = sb - sa
            if not seg_v.any():
                continue
            seg_b = seg_v.copy()
            det_idx = np.nonzero(seg_v)[0]
            if len(det_idx) >= 2:
                for a, b in zip(det_idx[:-1], det_idx[1:]):
                    if 1 < (b - a) <= 3:
                        seg_b[a : b + 1] = True
            bridged_f[sa:sb] = seg_b
            seg_w = np.where(seg_b, 1.0, 0.0).astype(np.float64)
            # Soft 1-frame ramp at occlusion entry/exit boundaries
            for j in range(seg_len):
                if seg_b[j]:
                    prev_ok = j > 0 and seg_b[j - 1]
                    next_ok = j + 1 < seg_len and seg_b[j + 1]
                    if (j > 0 and not prev_ok) or (j + 1 < seg_len and not next_ok):
                        seg_w[j] = 0.60
            weights[sa:sb] = seg_w
        valid = bridged_f

    return {
        "target_type": target_type,
        "crops": crops,
        "boxes": boxes,
        "canvas": (cw, ch),
        "src_size": (int(W), int(H)),
        "weights": weights.tolist(),
        "detected": valid.tolist(),
        "detected_count": int(valid.sum()),
        "target_rect": target_rects,
        "crop_factor": float(crop_factor),
        "scene_cuts": eff_cuts,
    }


# ----------------------------------------------------------------------------
# MiniMax-H3 Internal Img2Img Runner
# ----------------------------------------------------------------------------

def _call_comfy_node(cls_name: str, **kwargs):
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(cls_name)
    if cls is None:
        raise RuntimeError(f"Required ComfyUI node '{cls_name}' is not installed/registered.")
    if hasattr(cls, "execute") and callable(getattr(cls, "execute")):
        exec_fn = getattr(cls, "execute")
        try:
            sig = inspect.signature(exec_fn)
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_varkw:
                kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        except Exception:
            pass
        res = exec_fn(**kwargs)
    else:
        inst = cls()
        fn = getattr(inst, cls.FUNCTION)
        res = fn(**kwargs)
    return res.result if hasattr(res, "result") else res


def _align_h3_frames(frames: torch.Tensor) -> tuple[torch.Tensor, int]:
    orig_n = int(frames.shape[0])
    target_n = max(5, orig_n)
    while target_n % 17 != 5:
        target_n += 1
    if target_n == orig_n:
        return frames, orig_n
    pad = frames[-1:].repeat(target_n - orig_n, 1, 1, 1)
    return torch.cat([frames, pad], dim=0).contiguous(), orig_n


def _release_cloned_patcher(cloned, orig_model=None) -> None:
    """Safely detach a cloned ModelPatcher from ComfyUI's current_loaded_models and clear
    its patch references without unloading or mutating the original upstream model.
    Prevents 'Potential memory leak detected ... full garbage collect' stalls across passes/shots.
    """
    if cloned is None or cloned is orig_model:
        return
    try:
        loaded = getattr(mm, "current_loaded_models", None)
        if isinstance(loaded, list):
            for idx in range(len(loaded) - 1, -1, -1):
                lm = loaded[idx]
                if getattr(lm, "model", None) is cloned:
                    # Detach clone entry without moving shared base weights off GPU
                    loaded.pop(idx)
    except Exception:
        pass
    for attr in ("object_patches", "object_patches_backup", "patches", "wrappers", "callbacks"):
        try:
            obj = getattr(cloned, attr, None)
            if isinstance(obj, dict):
                obj.clear()
        except Exception:
            pass


def _clamp_h3_refine_shift(model, max_shift: float = _REFINE_MAX_SHIFT):
    """Automatically clamp high video sigma shift (e.g. 12.0 used for full generation)
    down to a refiner-safe value on a cloned model so low-denoise / 4-step crop refinement
    does not suffer from excessive initial noise or large final sigma jumps.
    Does not mutate the upstream workflow model.
    """
    ms = None
    try:
        if hasattr(model, "get_model_object"):
            ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is None:
        ms = getattr(getattr(model, "model", None), "model_sampling", None)

    cur_shift = getattr(ms, "shift", None)
    if cur_shift is None:
        return model, None, None
    try:
        cur_shift_f = float(cur_shift)
    except Exception:
        return model, None, None

    if cur_shift_f <= float(max_shift) + 1e-6:
        return model, cur_shift_f, cur_shift_f

    cur_audio_shift = getattr(ms, "audio_shift", 3.0)
    try:
        cur_audio_shift_f = float(cur_audio_shift) if cur_audio_shift is not None else 3.0
    except Exception:
        cur_audio_shift_f = 3.0

    # Prefer ComfyUI's native MiniMaxH3SigmaShift node when available
    if "MiniMaxH3SigmaShift" in comfy_nodes.NODE_CLASS_MAPPINGS:
        try:
            shifted = _call_comfy_node(
                "MiniMaxH3SigmaShift",
                model=model,
                shift_video=float(max_shift),
                shift_audio=cur_audio_shift_f,
            )[0]
            return shifted, float(max_shift), cur_shift_f
        except Exception as exc:
            print(f"[H3-Refiner] MiniMaxH3SigmaShift fallback ({exc}); patching model_sampling directly.")

    # Direct safe fallback: clone model and patch a deep-copied model_sampling
    try:
        m = model.clone()
        ms_copy = copy.deepcopy(ms)
        if hasattr(ms_copy, "set_parameters"):
            try:
                sig = inspect.signature(ms_copy.set_parameters)
                kw = {"shift": float(max_shift)}
                if "audio_shift" in sig.parameters:
                    kw["audio_shift"] = cur_audio_shift_f
                ms_copy.set_parameters(**kw)
            except Exception:
                ms_copy.shift = float(max_shift)
        else:
            ms_copy.shift = float(max_shift)
        m.add_object_patch("model_sampling", ms_copy)
        return m, float(max_shift), cur_shift_f
    except Exception as exc:
        print(f"[H3-Refiner] Auto shift clamp skipped: {exc}")
        return model, cur_shift_f, cur_shift_f


def _patch_h3_model_for_mask(model):
    m = model.clone()
    base = getattr(m, "model", None)
    if base is not None and hasattr(base, "_denoise_mask_conds"):
        orig_conds = base._denoise_mask_conds

        def _audio_only_conds(denoise_mask, latent_shapes):
            out = dict(orig_conds(denoise_mask, latent_shapes))
            out.pop("denoise_mask", None)
            return out

        m.add_object_patch("_denoise_mask_conds", _audio_only_conds)

    if base is not None and hasattr(base, "scale_latent_inpaint"):
        orig_inpaint = base.scale_latent_inpaint

        def _renoised(sigma, noise, latent_image, x=None, denoise_mask=None, **kwargs):
            import comfy.ldm.minimax.model as _mmx

            shapes = getattr(base, "latent_shapes", None)
            if shapes is None or len(shapes) < 2:
                return orig_inpaint(sigma=sigma, noise=noise, latent_image=latent_image, **kwargs)
            cleans = comfy.utils.unpack_latents(latent_image, shapes)
            noises = comfy.utils.unpack_latents(noise, shapes)
            ms = base.model_sampling
            s = sigma.reshape([sigma.shape[0]] + [1] * (cleans[0].ndim - 1))
            cleans[0] = ms.noise_scaling(s, noises[0], cleans[0])
            scale = base.audio_scale()
            if scale != 1.0:
                sigma_v = sigma.clamp(min=1e-6)
                sigma_a = _mmx.time_shift_sigma(sigma_v, ms.shift, ms.audio_shift)
                factor = (sigma_v / sigma_a) / scale
                cleans[1] = cleans[1] * factor.view(
                    factor.shape[:1] + (1,) * (cleans[1].ndim - 1)
                ).to(cleans[1].dtype)
            return comfy.utils.pack_latents(cleans)[0]

        m.add_object_patch("scale_latent_inpaint", _renoised)
    return m


def _pick_auto_face_ref(face_track: dict) -> torch.Tensor | None:
    crops = face_track.get("crops")
    boxes = face_track.get("boxes") or []
    detected = face_track.get("detected") or []
    if crops is None or int(crops.shape[0]) == 0:
        return None
    B = int(crops.shape[0])
    cand_indices = [i for i in range(B) if i < len(detected) and detected[i]] or list(range(B))
    step = max(1, len(cand_indices) // 32)
    best_i = cand_indices[0]
    best_score = -1.0
    for i in cand_indices[::step]:
        c = crops[i, ..., :3].float()
        H, W, _ = c.shape
        y0, y1 = H // 4, max(H // 4 + 2, (H * 3) // 4)
        x0, x1 = W // 4, max(W // 4 + 2, (W * 3) // 4)
        gray = c[y0:y1, x0:x1].mean(dim=-1)
        sharp = (gray[:, 1:] - gray[:, :-1]).abs().mean().item() + (gray[1:, :] - gray[:-1, :]).abs().mean().item()
        box_h = float(boxes[i][3]) if i < len(boxes) else 100.0
        score = sharp * (box_h ** 0.5)
        if score > best_score:
            best_score = score
            best_i = i
    return crops[best_i : best_i + 1, ..., :3].clone().contiguous()


def _ensure_picture1_prompt(prompt_text: str, has_ref: bool) -> str:
    txt = str(prompt_text or "").strip()
    if not has_ref or "picture 1" in txt.lower():
        return txt
    prefix = "Keep the facial identity of Picture 1 while strictly matching the exact mouth movement, expression, and head pose of the video"
    return f"{prefix}, {txt}" if txt else f"{prefix}, natural skin detail, sharp eyes"


def _encode_prompt(clip, text: str):
    tokens = clip.tokenize(str(text or ""))
    return clip.encode_from_tokens_scheduled(tokens)


def _run_h3_crop_refine(
    model,
    clip,
    vae_video,
    vae_audio,
    track: dict,
    prompt_text: str,
    denoise: float,
    steps: int,
    sampler_name: str,
    scheduler: str,
    seed: int,
    ref_image=None,
    spatial_masks=None,
    progress_cb=None,
) -> torch.Tensor:
    """Run MiniMax-H3 crop refinement, automatically splitting across detected scene cuts
    so 3D VAE / DiT temporal compression never blends or ghosts across hard shot boundaries.
    """
    B = int(track["crops"].shape[0])
    segs = _cuts_to_segments(B, track.get("scene_cuts"), min_len=5)
    if len(segs) <= 1:
        return _run_h3_crop_refine_single(
            model=model,
            clip=clip,
            vae_video=vae_video,
            vae_audio=vae_audio,
            track=track,
            prompt_text=prompt_text,
            denoise=denoise,
            steps=steps,
            sampler_name=sampler_name,
            scheduler=scheduler,
            seed=seed,
            ref_image=ref_image,
            spatial_masks=spatial_masks,
            progress_cb=progress_cb,
        )

    out_chunks = []
    n_segs = len(segs)
    det_all = track.get("detected") or [True] * B
    for si, (sa, sb) in enumerate(segs):
        sub_det = list(det_all[sa:sb])
        sub_crops = track["crops"][sa:sb]
        if not any(sub_det):
            # Target not present in this shot -> skip H3 pass and preserve original crops
            out_chunks.append(sub_crops[..., :3].contiguous().cpu())
            continue

        sub_track = {
            "target_type": track["target_type"],
            "crops": sub_crops,
            "boxes": list(track["boxes"][sa:sb]),
            "canvas": track["canvas"],
            "src_size": track["src_size"],
            "weights": list(track["weights"][sa:sb]) if "weights" in track else [1.0] * (sb - sa),
            "detected": sub_det,
            "detected_count": int(sum(1 for x in sub_det if x)),
            "target_rect": list(track["target_rect"][sa:sb]) if "target_rect" in track else [],
            "crop_factor": track["crop_factor"],
        }
        sub_sp = spatial_masks[sa:sb] if (spatial_masks is not None and int(spatial_masks.shape[0]) >= sb) else None

        def _sub_cb(lbl, frac, _si=si, _ns=n_segs):
            if progress_cb:
                progress_cb(f"Shot {_si + 1}/{_ns} {lbl}", (_si + float(frac)) / float(_ns))

        chunk_out = _run_h3_crop_refine_single(
            model=model,
            clip=clip,
            vae_video=vae_video,
            vae_audio=vae_audio,
            track=sub_track,
            prompt_text=prompt_text,
            denoise=denoise,
            steps=steps,
            sampler_name=sampler_name,
            scheduler=scheduler,
            seed=int(seed) + si * 17,
            ref_image=ref_image,
            spatial_masks=sub_sp,
            progress_cb=_sub_cb,
        )
        out_chunks.append(chunk_out)

    return torch.cat(out_chunks, dim=0).contiguous()


def _run_h3_crop_refine_single(
    model,
    clip,
    vae_video,
    vae_audio,
    track: dict,
    prompt_text: str,
    denoise: float,
    steps: int,
    sampler_name: str,
    scheduler: str,
    seed: int,
    ref_image=None,
    spatial_masks=None,
    progress_cb=None,
) -> torch.Tensor:
    crops = track["crops"]
    cw, ch = track["canvas"]
    padded_crops, orig_n = _align_h3_frames(crops)
    total_f = int(padded_crops.shape[0])

    if progress_cb:
        progress_cb("Conditioning...", 0.10)

    positive = None
    av_latent = None

    if "MiniMaxH3ReferenceToVideo" in comfy_nodes.NODE_CLASS_MAPPINGS:
        r2v_cls = comfy_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3ReferenceToVideo"]
        param_names = set()
        if hasattr(r2v_cls, "execute") and callable(getattr(r2v_cls, "execute")):
            try:
                param_names = set(inspect.signature(r2v_cls.execute).parameters.keys())
            except Exception:
                param_names = set()
        if not param_names and hasattr(r2v_cls, "INPUT_TYPES"):
            try:
                r2v_inputs = r2v_cls.INPUT_TYPES()
                param_names = set(r2v_inputs.get("required", {}).keys()) | set(r2v_inputs.get("optional", {}).keys())
            except Exception:
                param_names = set()

        kw = {}
        if not param_names or "clip" in param_names:
            kw["clip"] = clip
        if not param_names or "prompt" in param_names:
            kw["prompt"] = str(prompt_text or "")
        if "positive" in param_names:
            positive = _encode_prompt(clip, prompt_text)
            kw["positive"] = positive
        if not param_names or "vae" in param_names:
            kw["vae"] = vae_video
        elif "vae_video" in param_names:
            kw["vae_video"] = vae_video
        if not param_names or "audio_vae" in param_names:
            kw["audio_vae"] = vae_audio
        elif "vae_audio" in param_names:
            kw["vae_audio"] = vae_audio
        if not param_names or "width" in param_names:
            kw["width"] = int(cw)
        if not param_names or "height" in param_names:
            kw["height"] = int(ch)
        if not param_names or "length" in param_names:
            kw["length"] = int(total_f)
        if "batch_size" in param_names:
            kw["batch_size"] = 1
        if "ref_image_size" in param_names:
            kw["ref_image_size"] = "match"

        if ref_image is not None:
            ref_one = ref_image[:1, ..., :3]
            if "ref_images" in param_names:
                kw["ref_images"] = {"ref_image_0": ref_one}
            else:
                for rk in ("ref_image_0", "ref_image_1", "reference_image", "image"):
                    if rk in param_names:
                        kw[rk] = ref_one
                        break

        res = _call_comfy_node("MiniMaxH3ReferenceToVideo", **kw)
        if len(res) >= 3:
            positive, _neg, av_latent = res[0], res[1], res[2]
        elif len(res) == 2:
            positive, av_latent = res[0], res[1]
        elif len(res) == 1:
            positive = res[0]
    elif "EmptyMiniMaxH3LatentAV" in comfy_nodes.NODE_CLASS_MAPPINGS:
        positive = _encode_prompt(clip, prompt_text)
        av_latent = _call_comfy_node(
            "EmptyMiniMaxH3LatentAV", width=int(cw), height=int(ch), length=int(total_f), batch_size=1
        )[0]
    else:
        raise RuntimeError("MiniMaxH3ReferenceToVideo / EmptyMiniMaxH3LatentAV node not found in ComfyUI.")

    if positive is None:
        positive = _encode_prompt(clip, prompt_text)
    if av_latent is None:
        av_latent = _call_comfy_node(
            "EmptyMiniMaxH3LatentAV", width=int(cw), height=int(ch), length=int(total_f), batch_size=1
        )[0]

    samples = av_latent["samples"]
    is_nested = isinstance(samples, comfy.nested_tensor.NestedTensor) or getattr(samples, "is_nested", False)
    if not is_nested:
        raise RuntimeError("Expected MiniMax-H3 NestedTensor AV latent.")
    members = list(samples.unbind())
    video_tmpl = members[0]

    encoded = vae_video.encode(padded_crops[..., :3])
    if encoded.ndim == 4:
        encoded = encoded.unsqueeze(0).movedim(1, 2)
    tgt_t = video_tmpl.shape[-3]
    if encoded.shape[-3] > tgt_t:
        encoded = encoded[..., :tgt_t, :, :]
    elif encoded.shape[-3] < tgt_t:
        pad_t = video_tmpl[..., : tgt_t - encoded.shape[-3], :, :].to(encoded.device, encoded.dtype)
        encoded = torch.cat([encoded, pad_t], dim=-3)
    members[0] = encoded.to(video_tmpl.device, video_tmpl.dtype)

    av_latent = dict(av_latent)
    av_latent["samples"] = comfy.nested_tensor.NestedTensor(tuple(members))

    # Auto-clamp high shift_video (e.g. 12 -> 5.0) on cloned refine model to prevent
    # grainy residual noise in low-denoise / 4-step refinement while leaving upstream model intact.
    eff_model = model
    work_model = None
    guider = None
    out_latent = None
    vid_lat = None
    vmask = None
    audio_zero = None
    try:
        if float(denoise) < 0.85:
            eff_model, applied_sh, orig_sh = _clamp_h3_refine_shift(model, _REFINE_MAX_SHIFT)
            if orig_sh is not None and applied_sh is not None and orig_sh > applied_sh + 1e-3:
                print(f"[H3-Refiner] Auto-clamped video shift for {track['target_type']} refine: {orig_sh:.1f} -> {applied_sh:.1f}")

        # Per-frame denoise scaling by target size
        work_model = _patch_h3_model_for_mask(eff_model)
        is_hand = track["target_type"] == "hand"
        px_small = 25.0 if is_hand else 30.0
        px_large = 150.0 if is_hand else 140.0
        min_mult = 0.60 if is_hand else 0.70
        cf = max(float(track["crop_factor"]), 1e-6)
        sizes = np.array([b[3] / cf for b in track["boxes"]], dtype=np.float64)
        t = np.clip((sizes - px_small) / max(px_large - px_small, 1e-6), 0.0, 1.0)
        mult = np.clip(_smooth(1.0 + (min_mult - 1.0) * t, 9), 0.55 if is_hand else 0.65, 1.0)

        eff_denoise = float(denoise)
        tgt_h, tgt_w = int(video_tmpl.shape[-2]), int(video_tmpl.shape[-1])

        if not is_hand:
            # Face Pass: absorb size-based scaling into eff_denoise and keep video noise_mask = 1.0.
            # Avoids fractional KSamplerX0Inpaint re-noising (0.40..0.80) fighting res_multistep,
            # which caused grainy noise on close-up and dark-scene faces.
            face_scale = float(np.clip(np.percentile(mult, 65), 0.70, 1.0))
            eff_denoise = max(0.01, min(1.0, float(denoise) * face_scale))
            vmask = torch.ones(
                (video_tmpl.shape[0], video_tmpl.shape[1], tgt_t, tgt_h, tgt_w),
                device=video_tmpl.device,
                dtype=video_tmpl.dtype,
            )
        else:
            # Hand Pass: absorb size-based scaling into eff_denoise and keep noise_mask strictly binary
            # (1.0 on detected latent frames, 0.0 on undetected latent frames).
            # Eliminates fractional spatial/temporal mask speckles caused by KSamplerX0Inpaint + res_multistep.
            det_flags = track.get("detected")
            if det_flags and len(det_flags) == len(mult):
                det_arr = np.asarray(det_flags, dtype=bool)
            else:
                det_arr = np.ones(len(mult), dtype=bool)

            active_mult = mult[det_arr] if det_arr.any() else mult
            hand_scale = float(np.clip(np.percentile(active_mult, 65), 0.70, 1.0))
            eff_denoise = max(0.01, min(1.0, float(denoise) * hand_scale))

            if det_arr.any() and (~det_arr).any():
                bin_f = det_arr.astype(np.float32)
                if len(bin_f) < total_f:
                    bin_f = np.concatenate([bin_f, np.repeat(bin_f[-1:], total_f - len(bin_f))])
                elif len(bin_f) > total_f:
                    bin_f = bin_f[:total_f]
                s = torch.from_numpy(bin_f).float().view(1, 1, -1)
                s = (F.interpolate(s, size=int(tgt_t), mode="linear", align_corners=True) >= 0.5).float()
                s = s.view(1, 1, int(tgt_t), 1, 1).to(video_tmpl.device, video_tmpl.dtype)
                vmask = s.expand(video_tmpl.shape[0], video_tmpl.shape[1], tgt_t, tgt_h, tgt_w).contiguous()
            else:
                vmask = torch.ones(
                    (video_tmpl.shape[0], video_tmpl.shape[1], tgt_t, tgt_h, tgt_w),
                    device=video_tmpl.device,
                    dtype=video_tmpl.dtype,
                )

        audio_zero = torch.zeros_like(members[1], device=video_tmpl.device) if len(members) > 1 else None
        av_latent["noise_mask"] = comfy.nested_tensor.NestedTensor(
            (vmask.to(video_tmpl.device, video_tmpl.dtype),) + ((audio_zero,) if audio_zero is not None else ())
        )
        del vmask, audio_zero
        vmask = None
        audio_zero = None

        if progress_cb:
            progress_cb("Sampling...", 0.30)

        sigmas = _call_comfy_node(
            "BasicScheduler", model=work_model, scheduler=scheduler, steps=int(steps), denoise=float(eff_denoise)
        )[0]
        sampler = _call_comfy_node("KSamplerSelect", sampler_name=sampler_name)[0]
        noise = _call_comfy_node("RandomNoise", noise_seed=int(seed))[0]

        if "BasicGuider" in comfy_nodes.NODE_CLASS_MAPPINGS:
            guider = _call_comfy_node("BasicGuider", model=work_model, conditioning=positive)[0]
        else:
            negative = _encode_prompt(clip, "")
            guider = _call_comfy_node(
                "CFGGuider", model=work_model, positive=positive, negative=negative, cfg=_FIXED_CFG
            )[0]

        out_latent = _call_comfy_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=av_latent,
        )[0]

        if progress_cb:
            progress_cb("VAE decoding...", 0.80)

        out_samples = out_latent["samples"]
        vid_lat = (
            out_samples.unbind()[0]
            if isinstance(out_samples, comfy.nested_tensor.NestedTensor) or getattr(out_samples, "is_nested", False)
            else out_samples
        )

        decoded = vae_video.decode(vid_lat)
        if decoded.ndim == 5:
            decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
        decoded = decoded[:orig_n, ..., :3].contiguous().cpu()
        if decoded.shape[0] < orig_n and decoded.shape[0] > 0:
            decoded = torch.cat([decoded, decoded[-1:].repeat(orig_n - decoded.shape[0], 1, 1, 1)], dim=0)
        return decoded
    finally:
        # Release cloned patchers and intermediate GPU/CPU latents before next shot or pass
        guider = None
        out_latent = None
        vid_lat = None
        vmask = None
        audio_zero = None
        av_latent = None
        positive = None
        padded_crops = None
        encoded = None
        _release_cloned_patcher(work_model, orig_model=model)
        _release_cloned_patcher(eff_model, orig_model=model)
        work_model = None
        eff_model = None
        gc.collect()
        mm.soft_empty_cache()


# ----------------------------------------------------------------------------
# SAM Mask & Sub-pixel Stitch Back
# ----------------------------------------------------------------------------

def _compute_sam_masks(
    crops: torch.Tensor,
    sam_model,
    track: dict,
    sam_model_name: str = "none",
    threshold: float = 0.93,
    temporal_smooth: int = 5,
):
    """Per-frame SAM masks on INPUT crops (external SAMLoader or built-in loader)."""
    use_external = sam_model is not None
    backend_kind, builtin_obj = None, None

    if not use_external:
        if not sam_model_name or sam_model_name == "none":
            return None
        try:
            backend_kind, builtin_obj = _load_builtin_sam(sam_model_name)
        except Exception as exc:
            print(f"[H3-Refiner] Built-in SAM '{sam_model_name}' unavailable: {exc}")
            return None
        if builtin_obj is None:
            return None

    rects = track["target_rect"]
    B, ch, cw, _ = crops.shape
    masks = torch.zeros((B, ch, cw), dtype=torch.float32)

    try:
        dev = mm.get_torch_device()
    except Exception:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use_external:
        sam_obj = sam_model if not hasattr(sam_model, "sam_wrapper") else sam_model.sam_wrapper
        if hasattr(sam_obj, "prepare_device"):
            sam_obj.prepare_device()
        try:
            for i in range(B):
                mm.throw_exception_if_processing_interrupted()
                rx, ry, rw, rh = rects[i]
                bbox = [max(0, int(rx)), max(0, int(ry)), min(cw, int(rx + rw)), min(ch, int(ry + rh))]
                pts = [(int(rx + rw * 0.5), int(ry + rh * 0.5))]
                img = (crops[i, ..., :3].detach().float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                try:
                    det = sam_obj.predict(img, pts, [1], bbox, threshold)
                except Exception:
                    det = None
                if det:
                    m = det[0] if not isinstance(det, torch.Tensor) else det
                    m = torch.as_tensor(np.asarray(m), dtype=torch.float32).squeeze()
                    if m.shape[-2:] == (ch, cw):
                        masks[i] = (m > 0.5).float()
        finally:
            if hasattr(sam_obj, "release_device"):
                try:
                    sam_obj.release_device()
                except Exception:
                    pass

    elif backend_kind == "ultralytics":
        dev_arg = 0 if (isinstance(dev, torch.device) and dev.type == "cuda") else "cpu"
        try:
            for i in range(B):
                mm.throw_exception_if_processing_interrupted()
                rx, ry, rw, rh = rects[i]
                bbox = [max(0, int(rx)), max(0, int(ry)), min(cw, int(rx + rw)), min(ch, int(ry + rh))]
                if bbox[2] <= bbox[0] + 2 or bbox[3] <= bbox[1] + 2:
                    continue
                img_bgr = _to_bgr_u8(crops[i])
                pt_xy = [[int(rx + rw * 0.5), int(ry + rh * 0.5)]]
                is_hand_prompt = track.get("target_type") == "hand"
                try:
                    if is_hand_prompt:
                        # For irregular/curved hands, bbox-only avoids forcing a positive point onto background gaps (e.g. ocean/sand)
                        res = builtin_obj.predict(img_bgr, bboxes=[bbox], device=dev_arg, verbose=False)[0]
                    else:
                        try:
                            res = builtin_obj.predict(
                                img_bgr, bboxes=[bbox], points=[pt_xy], labels=[[1]], device=dev_arg, verbose=False
                            )[0]
                        except Exception:
                            res = builtin_obj.predict(img_bgr, bboxes=[bbox], device=dev_arg, verbose=False)[0]
                    if getattr(res, "masks", None) is not None and len(res.masks.data) > 0:
                        m = res.masks.data[0].detach().float().cpu()
                        if m.shape[-2:] != (ch, cw):
                            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(ch, cw), mode="bilinear", align_corners=False).squeeze()
                        masks[i] = (m > 0.5).float()
                except Exception:
                    pass
        finally:
            try:
                builtin_obj.to("cpu")
            except Exception:
                pass
            mm.soft_empty_cache()

    elif backend_kind == "segment_anything":
        try:
            builtin_obj.model.to(dev)
            for i in range(B):
                mm.throw_exception_if_processing_interrupted()
                rx, ry, rw, rh = rects[i]
                bbox = np.array([max(0, int(rx)), max(0, int(ry)), min(cw, int(rx + rw)), min(ch, int(ry + rh))], dtype=np.float32)
                pt = np.array([[rx + rw * 0.5, ry + rh * 0.5]], dtype=np.float32)
                lbl = np.array([1], dtype=np.int32)
                img = (crops[i, ..., :3].detach().float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                try:
                    builtin_obj.set_image(img)
                    pred_masks, _scores, _logits = builtin_obj.predict(
                        point_coords=pt, point_labels=lbl, box=bbox[None, :], multimask_output=False
                    )
                    if pred_masks is not None and len(pred_masks) > 0:
                        m = torch.as_tensor(pred_masks[0], dtype=torch.float32)
                        if m.shape[-2:] == (ch, cw):
                            masks[i] = (m > 0.5).float()
                except Exception:
                    pass
        finally:
            try:
                builtin_obj.model.to("cpu")
            except Exception:
                pass
            mm.soft_empty_cache()

    is_hand_sam = track.get("target_type") == "hand"
    yy_g = torch.arange(ch, dtype=torch.float32).view(-1, 1)
    xx_g = torch.arange(cw, dtype=torch.float32).view(1, -1)

    for i in range(B):
        rx, ry, rw, rh = rects[i]
        rcx, rcy = rx + rw * 0.5, ry + rh * 0.5
        rect_area = max(1.0, rw * rh)

        if masks[i].max() <= 0:
            radx, rady = max(rw * 0.55, 4.0), max(rh * 0.55, 4.0)
            masks[i] = (((xx_g - rcx) / radx) ** 2 + ((yy_g - rcy) / rady) ** 2 <= 1.0).float()
        elif is_hand_sam:
            # 1) Clip runaway SAM leaks (e.g. grabbing thighs, legs, skirt, torso, or float)
            m_area = float(masks[i].sum().item())
            if m_area > rect_area * 2.4 or m_area > float(ch * cw) * 0.35:
                clip_rx, clip_ry = max(rw * 0.72, 14.0), max(rh * 0.72, 14.0)
                clip_ell = (((xx_g - rcx) / clip_rx) ** 2 + ((yy_g - rcy) / clip_ry) ** 2 <= 1.0).float()
                masks[i] = masks[i] * clip_ell

            # 2) Recover missed/fragmented SAM masks on motion-blurred hands
            x0, y0 = max(0, int(rx)), max(0, int(ry))
            x1, y1 = min(cw, int(rx + rw)), min(ch, int(ry + rh))
            in_rect = float(masks[i, y0:y1, x0:x1].sum().item()) if (x1 > x0 and y1 > y0) else 0.0
            if in_rect < rect_area * 0.16:
                radx, rady = max(rw * 0.42, 4.0), max(rh * 0.42, 4.0)
                inner_ell = (((xx_g - rcx) / radx) ** 2 + ((yy_g - rcy) / rady) ** 2 <= 1.0).float()
                masks[i] = torch.maximum(masks[i], inner_ell)

    # Temporal smoothing for face only, strictly within each shot segment (never across scene cuts)
    eff_ts = 1 if track.get("target_type") == "hand" else int(temporal_smooth)
    if eff_ts > 1 and B > 2:
        segs = _cuts_to_segments(B, track.get("scene_cuts"), min_len=1)
        out_m = masks.clone()
        for sa, sb in segs:
            seg_b = sb - sa
            if seg_b <= 2:
                continue
            w = min(eff_ts | 1, seg_b if seg_b % 2 else seg_b - 1)
            if w >= 3:
                pad = w // 2
                seg_t = F.pad(
                    masks[sa:sb].permute(1, 2, 0).reshape(-1, 1, seg_b).contiguous(),
                    (pad, pad),
                    mode="replicate",
                )
                kern = torch.ones(1, 1, w, dtype=seg_t.dtype, device=seg_t.device) / w
                out_m[sa:sb] = F.conv1d(seg_t, kern).reshape(ch, cw, seg_b).permute(2, 0, 1).contiguous()
        masks = out_m
    return masks


def _stitch_back(
    base_images: torch.Tensor,
    refined_crops: torch.Tensor,
    track: dict,
    feather: int = 6,
    mask_dilation: int = 16,
    colour_match: float = _COLOUR_MATCH,
    masks=None,
    in_place: bool = False,
) -> torch.Tensor:
    boxes = track["boxes"]
    B = min(len(boxes), refined_crops.shape[0], base_images.shape[0])
    weights = track["weights"]
    cw, ch = track["canvas"]
    W, H = track["src_size"]
    rects = track["target_rect"]
    is_hand = track.get("target_type") == "hand"

    try:
        dev = mm.get_torch_device()
    except Exception:
        dev = base_images.device
    dt = base_images.dtype
    out = base_images if (in_place and base_images.shape[-1] == 3) else base_images[..., :3].clone()

    per_frame_mb = (H * W * 3 * 4) / (2 ** 20)
    chunk = max(1, min(24, int(768 / max(per_frame_mb, 1e-6))))
    edge_guard = _feather_mask(ch, cw, max(12, cw // 16), dev, torch.float32).view(1, 1, ch, cw)

    for c0 in range(0, B, chunk):
        mm.throw_exception_if_processing_interrupted()
        c1 = min(c0 + chunk, B)
        n = c1 - c0
        bh_mid = float(boxes[(c0 + c1 - 1) // 2][3])
        mag = ch / max(bh_mid, 1.0)
        f_can = max(1, min(int(round(feather * mag)), ch // 3))

        ring_can = None
        if masks is not None:
            mk = masks[c0:c1].to(dev).float()
            mk = (
                F.interpolate(mk.unsqueeze(1), size=(ch, cw), mode="bilinear", align_corners=False)
                if mk.shape[-2:] != (ch, cw)
                else mk.unsqueeze(1)
            )
            if is_hand:
                # Tight hand core + smooth outward feather:
                # Keep actual SAM hand pixels (`mk`) at 1.0, dilate modestly (`hand_dil`) for fingertips,
                # and feather smoothly into surrounding background without creating a hard oval cutoff.
                hand_dil = max(4, min(int(mask_dilation), 7))
                f_hand = max(3, min(int(round(min(float(feather), 2.5) * mag)), 16))
                mk_dil = _dilate_mask(mk, hand_dil)
                blur_outer = _gaussian_blur_mask(mk_dil, f_hand)
                core_solid = _gaussian_blur_mask(mk, 3)
                mask_can = (torch.maximum(blur_outer, core_solid) * edge_guard).clamp(0, 1)
                # Background ring strictly outside the hand mask for tint-free colour matching
                r_out = _dilate_mask(mk_dil, 48)
                r_in = _dilate_mask(mk_dil, 16)
                ring_can = ((r_out - r_in).clamp(0, 1) * edge_guard).clamp(0, 1)
            else:
                if mask_dilation > 0:
                    mk = _dilate_mask(mk, int(mask_dilation))
                mask_can = (_gaussian_blur_mask(mk, f_can) * edge_guard).clamp(0, 1)
        else:
            if is_hand:
                hand_dil = max(4, min(int(mask_dilation), 7))
                f_hand = max(3, min(int(round(min(float(feather), 2.5) * mag)), 16))
                mask_can = (
                    torch.cat(
                        [
                            _ellipse_mask(ch, cw, rects[i], hand_dil, f_hand, dev, torch.float32)
                            for i in range(c0, c1)
                        ],
                        dim=0,
                    )
                    * edge_guard
                ).clamp(0, 1)
                ring_can = (
                    torch.cat(
                        [
                            (_ellipse_mask(ch, cw, rects[i], hand_dil + 48, 0, dev, torch.float32)
                             - _ellipse_mask(ch, cw, rects[i], hand_dil + 16, 0, dev, torch.float32)).clamp(0, 1)
                            for i in range(c0, c1)
                        ],
                        dim=0,
                    )
                    * edge_guard
                ).clamp(0, 1)
            else:
                mask_can = (
                    torch.cat(
                        [
                            _ellipse_mask(ch, cw, rects[i], int(mask_dilation), f_can, dev, torch.float32)
                            for i in range(c0, c1)
                        ],
                        dim=0,
                    )
                    * edge_guard
                ).clamp(0, 1)

        patch_can = refined_crops[c0:c1, ..., :3].to(dev).movedim(-1, 1).float()
        if mag > 1.25:
            patch_can = _aa_prefilter_rgb(patch_can, mag)

        th = torch.empty((n, 2, 3), dtype=torch.float32, device=dev)
        for j, i in enumerate(range(c0, c1)):
            x, y, bw, bh = (float(v) for v in boxes[i])
            th[j, 0, 0], th[j, 0, 1], th[j, 0, 2] = W / bw, 0.0, (W - 2.0 * x) / bw - 1.0
            th[j, 1, 0], th[j, 1, 1], th[j, 1, 2] = 0.0, H / bh, (H - 2.0 * y) / bh - 1.0
        grid = F.affine_grid(th, (n, 3, int(H), int(W)), align_corners=False)

        patch_chw = F.grid_sample(patch_can, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        m_chw = F.grid_sample(mask_can.to(dev), grid, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0, 1)
        base_chw = out[c0:c1].to(dev).movedim(-1, 1).float()

        if colour_match > 0.0:
            if is_hand and ring_can is not None:
                # For hands, measure colour/exposure shift ONLY on the surrounding background ring
                # (prevents sharpened/thinner fingers from biasing the mean and tinting sand/sky pink!)
                r_chw = F.grid_sample(ring_can.to(dev), grid, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0, 1)
                rsum = r_chw.sum(dim=(2, 3), keepdim=True)
                valid_r = (rsum > 16.0).to(r_chw.dtype)
                rsum_safe = rsum.clamp_min(1e-6)
                rbmu = (base_chw * r_chw).sum(dim=(2, 3), keepdim=True) / rsum_safe
                rpmu = (patch_chw * r_chw).sum(dim=(2, 3), keepdim=True) / rsum_safe
                delta = ((rbmu - rpmu).clamp(-0.08, 0.08)) * valid_r
                patch_chw = (patch_chw + delta * float(colour_match)).clamp(0, 1)
            else:
                wsum = m_chw.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                bmu = (base_chw * m_chw).sum(dim=(2, 3), keepdim=True) / wsum
                pmu = (patch_chw * m_chw).sum(dim=(2, 3), keepdim=True) / wsum
                bsd = (((base_chw - bmu) ** 2 * m_chw).sum(dim=(2, 3), keepdim=True) / wsum).sqrt().clamp_min(1e-4)
                psd = (((patch_chw - pmu) ** 2 * m_chw).sum(dim=(2, 3), keepdim=True) / wsum).sqrt().clamp_min(1e-4)
                gain = (bsd / psd).clamp(0.85, 1.15)
                adj = (patch_chw - pmu) * gain + bmu
                patch_chw = (patch_chw + (adj - patch_chw) * float(colour_match)).clamp(0, 1)

        wv = torch.ones((n, 1, 1, 1), device=dev, dtype=torch.float32)
        for j, i in enumerate(range(c0, c1)):
            wv[j] *= float(weights[i])
        m_eff = (m_chw * wv).clamp(0, 1)

        comp_chw = ((1.0 - m_eff) * base_chw + m_eff * patch_chw).clamp(0, 1)
        out[c0:c1] = comp_chw.movedim(1, -1).to(out.device, dt)

    return out


# ----------------------------------------------------------------------------
# Compact Cropped Comparison Video Builder (INPUT | RESULT)
# ----------------------------------------------------------------------------

def _resize_compare_tile(imgs: torch.Tensor, tile_size: int, chunk_size: int = 16) -> torch.Tensor:
    """Downscale [B, H, W, C] crops into compact [B, ts, ts, 3] CPU float32 tiles using 16-frame GPU chunks.
    Allows immediate release of full 512px/768px crops right after each refine pass.
    """
    ts = max(128, int(tile_size) // 2 * 2)
    B = int(imgs.shape[0])
    if B <= 0:
        return torch.zeros((0, ts, ts, 3), dtype=torch.float32)
    if imgs.shape[1] == ts and imgs.shape[2] == ts and imgs.shape[-1] >= 3:
        return imgs[..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0, 1).contiguous()

    try:
        dev = mm.get_torch_device()
    except Exception:
        dev = torch.device("cpu")

    out = torch.empty((B, ts, ts, 3), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for c0 in range(0, B, step):
        c1 = min(c0 + step, B)
        x = imgs[c0:c1, ..., :3].to(dev, dtype=torch.float32).movedim(-1, 1)
        y = F.interpolate(x, size=(ts, ts), mode="bilinear", align_corners=False)
        out[c0:c1] = y.movedim(1, -1).clamp(0, 1).cpu()
        del x, y
    return out


def _build_crop_compare_video(
    compare_pairs: list,
    fallback_orig: torch.Tensor,
    fallback_out: torch.Tensor,
    tile_size: int = 256,
) -> torch.Tensor:
    if not compare_pairs:
        compare_pairs = [("FULL", fallback_orig, fallback_out)]

    B = min(min(int(a.shape[0]), int(b.shape[0])) for _, a, b in compare_pairs)
    if B <= 0:
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    ts = max(128, int(tile_size) // 2 * 2)
    div = 2
    n_rows = len(compare_pairs)
    hdr_scale = max(2, int(round(ts / 128.0)))
    tag_scale = max(1, hdr_scale - 1)
    header_h = ((7 * hdr_scale + 4 * hdr_scale + 8) + 1) // 2 * 2

    total_w = ((ts * 2 + div) + 1) // 2 * 2
    total_h = ((header_h + n_rows * ts + max(0, n_rows - 1) * div) + 1) // 2 * 2

    comp = torch.full((B, total_h, total_w, 3), 0.08, dtype=torch.float32)
    comp[:, :header_h, :, 0] = 0.09
    comp[:, :header_h, :, 1] = 0.11
    comp[:, :header_h, :, 2] = 0.15
    comp[:, header_h - 2 : header_h, :, :] = 0.25
    comp[:, :, ts : ts + div, :] = 0.25

    for r_idx, (_label, orig_c, ref_c) in enumerate(compare_pairs):
        y0 = header_h + r_idx * (ts + div)
        y1 = y0 + ts
        if r_idx > 0:
            comp[:, y0 - div : y0, :, :] = 0.25
        comp[:, y0:y1, :ts, :] = _resize_compare_tile(orig_c[:B], ts)
        comp[:, y0:y1, ts + div : ts * 2 + div, :] = _resize_compare_tile(ref_c[:B], ts)

    in_w = _text_width("INPUT", hdr_scale)
    res_w = _text_width("RESULT", hdr_scale)
    hdr_y = max(2, (header_h - (7 * hdr_scale + 4 * hdr_scale)) // 2)
    in_x = max(4, (ts - in_w) // 2)
    res_x = ts + div + max(4, (ts - res_w) // 2)

    hdr_strip = comp[0, :header_h, :, :].clone()
    _draw_label(hdr_strip, in_x, hdr_y, "INPUT", hdr_scale, (0.95, 0.97, 1.0), (0.09, 0.11, 0.15))
    _draw_label(hdr_strip, res_x, hdr_y, "RESULT", hdr_scale, (0.30, 1.0, 0.55), (0.09, 0.11, 0.15))
    comp[:, :header_h, :, :] = hdr_strip.unsqueeze(0)

    for r_idx, (label, _, _) in enumerate(compare_pairs):
        y0 = header_h + r_idx * (ts + div)
        for i in range(B):
            _draw_label(comp[i], 6, y0 + 6, label, tag_scale, (1.0, 1.0, 1.0), (0.05, 0.06, 0.09))

    return comp


# ----------------------------------------------------------------------------
# Main All-in-One Node: ComfyUI-H3-Refiner
# ----------------------------------------------------------------------------

class ComfyUIH3Refiner:
    """All-in-One MiniMax-H3 Face & Dual-Hand Refiner with Range Trim, Face Picker & Cropped Compare."""

    @classmethod
    def INPUT_TYPES(cls):
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        dets = _detector_list()
        sams = _sam_model_list()
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae_video": ("VAE",),
                "vae_audio": ("VAE",),
                "target_mode": (["face_and_hands", "face_only", "hands_only"], {"default": "face_and_hands"}),
                "face_detector": (dets, {"default": _default_detector("face", dets[0])}),
                "hand_detector": (dets, {"default": _default_detector("hand", dets[0])}),
                "sam_model_name": (sams, {"default": "sam2.1_b.pt" if "sam2.1_b.pt" in sams else "none"}),
                "face_canvas_size": (["512", "768", "auto_capped_768"], {"default": "512"}),
                "hand_canvas_size": (["512", "768", "auto_capped_768"], {"default": "768"}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1}),
                "sampler_name": (samplers, {"default": "res_multistep" if "res_multistep" in samplers else samplers[0]}),
                "scheduler": (schedulers, {"default": "simple" if "simple" in schedulers else schedulers[0]}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "face_denoise": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01}),
                "hand_denoise": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.0, "step": 0.01}),
                "face_prompt": ("STRING", {
                    "default": "Keep the facial identity of Picture 1 while strictly matching the exact mouth movement, expression, and head pose of the video, natural skin detail, sharp eyes",
                    "multiline": True,
                }),
                "hand_prompt": ("STRING", {
                    "default": "strictly preserve the exact hand pose, finger curl, closed fist or open hand shape, wrist alignment, and background of the video, subtly clarify existing hand details with natural anatomy, do not open closed fists or spread fingers",
                    "multiline": True,
                }),
                "ui_state": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "face_ref_image": ("IMAGE",),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "compare_images", "preview", "fps", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Refiner"
    DESCRIPTION = "All-in-one MiniMax-H3 face & dual-hand video refiner with full-video face scan, range trim, built-in SAM, and cropped compare output."

    def run(
        self,
        model,
        clip,
        vae_video,
        vae_audio,
        target_mode,
        face_detector,
        hand_detector,
        sam_model_name,
        face_canvas_size,
        hand_canvas_size,
        steps,
        sampler_name,
        scheduler,
        seed,
        face_denoise,
        hand_denoise,
        face_prompt,
        hand_prompt,
        ui_state="{}",
        face_ref_image=None,
        unique_id=None,
    ):
        try:
            st = json.loads(ui_state) if ui_state else {}
        except Exception:
            st = {}

        video_path = str(st.get("video_path", "") or "")
        range_mode = str(st.get("range_mode", "all") or "all")
        trim_start = float(st.get("trim_start", 0.0))
        trim_end = float(st.get("trim_end", 1.0))
        snap_grid = bool(st.get("snap_grid", False))
        confidence = float(st.get("confidence", 0.35))
        feather = int(st.get("feather", 6))
        compare_tile_size = int(st.get("compare_tile_size", 256))

        _send_progress(unique_id, "Loading video...", 0.04)

        resolved = _resolve_video_path(video_path)
        if not resolved:
            raise ValueError("No input video. Drop a video or click Browse in the node UI.")
        images, audio, fps = _load_video_file(resolved, fallback_fps=24.0)

        if audio is None:
            audio = {"waveform": torch.zeros((1, 2, 1)), "sample_rate": 44100}

        total_B = int(images.shape[0])
        if total_B <= 0:
            raise ValueError("Input video contains 0 frames.")

        # Range selection
        if trim_start > 0.001 or trim_end < 0.999:
            s_idx = max(0, min(int(round(total_B * trim_start)), total_B - 1))
            e_idx = max(s_idx + 1, min(int(round(total_B * trim_end)), total_B))
        else:
            s_idx, e_idx = 0, total_B

        if snap_grid and (e_idx - s_idx) >= 5 and ((e_idx - s_idx) % 17 != 5):
            cur = e_idx - s_idx
            tgt = cur
            while tgt % 17 != 5:
                tgt += 1
            if tgt <= total_B:
                extra = tgt - cur
                add_r = min(extra, total_B - e_idx)
                e_idx += add_r
                s_idx -= min(extra - add_r, s_idx)

        # Single-buffer memory layout: avoid redundant full-resolution clones
        is_full_range = (s_idx == 0 and e_idx == total_B)
        if is_full_range:
            if images.shape[-1] == 3 and images.is_contiguous():
                work_range = images
            else:
                work_range = images[..., :3].contiguous()
                images = work_range
        else:
            work_range = images[s_idx:e_idx, ..., :3].clone().contiguous()
        preview = work_range.clone()

        do_face = target_mode in ("face_and_hands", "face_only")
        do_hands = target_mode in ("face_and_hands", "hands_only")

        scene_cuts = _detect_scene_cuts(work_range)
        sam_desc = sam_model_name if sam_model_name != "none" else "off"
        cuts_desc = f"  cuts={scene_cuts}" if scene_cuts else ""
        report_lines = [
            f"mode={target_mode}  range=[{s_idx}:{e_idx}) ({e_idx - s_idx}/{total_B}f @ {fps:.2f}fps)  sam={sam_desc}{cuts_desc}",
        ]
        compare_pairs = []

        target_face_cfg = st.get("target_face") if isinstance(st.get("target_face"), dict) else None
        target_face_id = str(target_face_cfg.get("id") or "auto") if target_face_cfg else "auto"

        face_boxes = None
        target_face_seq = None
        if do_face or (do_hands and target_face_id != "auto"):
            _send_progress(unique_id, "Detecting face...", 0.10)
            face_boxes, _ = _detect_clip(work_range, face_detector, confidence)
            face_anchor, other_anchors, target_samples = None, [], []
            face_app = None
            if target_face_id != "auto":
                face_app = _try_get_face_app()
                face_anchor, other_anchors, target_samples = _resolve_target_face_context(
                    target_face_cfg, images, face_app
                )

            if face_anchor is not None:
                _send_progress(unique_id, f"Matching target {target_face_cfg.get('label', target_face_id)}...", 0.11)
                face_seq = _track_target_face(
                    work_range, face_boxes, face_anchor, other_anchors, target_samples, s_idx, face_app
                )
                target_face_seq = face_seq
                report_lines.append(
                    f"target_face: {target_face_cfg.get('label', target_face_id)} (id={target_face_id}, seeds={len(target_samples)})"
                )
            else:
                face_seq = _track_single_face(face_boxes)

        # ---- PASS 1: FACE ----
        if do_face:

            face_track = _build_track_dict(
                work_range, face_seq, "face", _FACE_CROP_FACTOR, face_canvas_size, _FACE_SMOOTH, 41,
                scene_cuts=scene_cuts,
            )
            if face_track is not None:
                for i, bx in enumerate(face_track["boxes"]):
                    _draw_box_outline(preview[i], bx, (0.1, 1.0, 0.35), 2)

                def _cb_face(st_lbl, frac):
                    _send_progress(unique_id, f"Face Pass: {st_lbl}", 0.12 + frac * 0.32)

                if face_ref_image is not None:
                    eff_face_ref = face_ref_image
                    face_ref_src = "external"
                else:
                    eff_face_ref = _pick_auto_face_ref(face_track)
                    face_ref_src = "auto-crop" if eff_face_ref is not None else "none"
                eff_face_prompt = _ensure_picture1_prompt(face_prompt, eff_face_ref is not None)

                sam_m = None
                if sam_model_name and sam_model_name != "none":
                    _send_progress(unique_id, "Face Pass: SAM masking...", 0.11)
                    sam_m = _compute_sam_masks(face_track["crops"], None, face_track, sam_model_name=sam_model_name)

                ref_crops = _run_h3_crop_refine(
                    model=model,
                    clip=clip,
                    vae_video=vae_video,
                    vae_audio=vae_audio,
                    track=face_track,
                    prompt_text=eff_face_prompt,
                    denoise=face_denoise,
                    steps=steps,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    seed=seed,
                    ref_image=eff_face_ref,
                    progress_cb=_cb_face,
                )
                # Pre-downscale compare tiles immediately so full 512/768px crops can be freed right after stitch
                compare_pairs.append((
                    "FACE",
                    _resize_compare_tile(face_track["crops"], compare_tile_size),
                    _resize_compare_tile(ref_crops, compare_tile_size),
                ))
                face_track["crops"] = None
                _send_progress(unique_id, "Face Pass: Stitching...", 0.46)
                work_range = _stitch_back(
                    work_range,
                    ref_crops,
                    face_track,
                    feather=feather,
                    mask_dilation=_FACE_MASK_DILATION,
                    colour_match=_COLOUR_MATCH,
                    masks=sam_m,
                    in_place=True,
                )
                report_lines.append(
                    f"face: detected {face_track['detected_count']}/{e_idx - s_idx}f  canvas={face_track['canvas'][0]}x{face_track['canvas'][1]}  denoise={face_denoise:.2f}  ref={face_ref_src}"
                )
                del ref_crops, sam_m, face_track, eff_face_ref
                gc.collect()
            else:
                report_lines.append("face: skipped (not detected in selected range)")

        # ---- PASS 2: DUAL HANDS ----
        if do_hands:
            _send_progress(unique_id, "Detecting hands...", 0.50)
            hand_conf = max(0.15, float(confidence) * 0.65)
            hand_boxes, _ = _detect_clip(work_range, hand_detector, hand_conf)
            ref_face_seq = target_face_seq if target_face_seq is not None else (face_seq if "face_seq" in locals() else None)
            if ref_face_seq is not None:
                hand_boxes, kept_h, total_h = _filter_hands_for_target_face(
                    hand_boxes, ref_face_seq, face_boxes
                )
                lbl_f = target_face_cfg.get("label", target_face_id) if (target_face_seq is not None and target_face_cfg) else "auto-face"
                report_lines.append(
                    f"hands_filter: linked to {lbl_f} (kept {kept_h}/{total_h} detections)"
                )
            hand_tracks_raw = _track_dual_hands(hand_boxes, face_seq=ref_face_seq)
            hand_colors = [(0.0, 0.85, 1.0), (1.0, 0.3, 0.85)]

            if not hand_tracks_raw:
                report_lines.append("hands: skipped (no hand detected)")
            else:
                n_h = len(hand_tracks_raw)
                for hi, h_seq in enumerate(hand_tracks_raw):
                    h_track = _build_track_dict(
                        work_range, h_seq, "hand", _HAND_CROP_FACTOR, hand_canvas_size, _HAND_SMOOTH, 11,
                        scene_cuts=scene_cuts,
                    )
                    if h_track is None:
                        continue
                    col = hand_colors[hi % len(hand_colors)]
                    for i, bx in enumerate(h_track["boxes"]):
                        if h_track["detected"][i]:
                            _draw_box_outline(preview[i], bx, col, 2)

                    base_p = 0.52 + (hi / max(1, n_h)) * 0.38
                    span_p = 0.36 / max(1, n_h)

                    def _cb_hand(st_lbl, frac, _hi=hi, _bp=base_p, _sp=span_p):
                        _send_progress(unique_id, f"Hand {_hi + 1}/{n_h} Pass: {st_lbl}", _bp + frac * _sp)

                    sam_m = None
                    if sam_model_name and sam_model_name != "none":
                        _send_progress(unique_id, f"Hand {hi + 1}/{n_h} Pass: SAM masking...", base_p)
                        sam_m = _compute_sam_masks(h_track["crops"], None, h_track, sam_model_name=sam_model_name)

                    ref_crops = _run_h3_crop_refine(
                        model=model,
                        clip=clip,
                        vae_video=vae_video,
                        vae_audio=vae_audio,
                        track=h_track,
                        prompt_text=hand_prompt,
                        denoise=hand_denoise,
                        steps=steps,
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        seed=seed + 101 * (hi + 1),
                        ref_image=None,
                        spatial_masks=sam_m,
                        progress_cb=_cb_hand,
                    )
                    h_lbl = "HAND" if n_h == 1 else f"HAND {hi + 1}"
                    compare_pairs.append((
                        h_lbl,
                        _resize_compare_tile(h_track["crops"], compare_tile_size),
                        _resize_compare_tile(ref_crops, compare_tile_size),
                    ))
                    h_track["crops"] = None

                    _send_progress(unique_id, f"Hand {hi + 1}/{n_h} Pass: Stitching...", base_p + span_p)
                    work_range = _stitch_back(
                        work_range,
                        ref_crops,
                        h_track,
                        feather=feather,
                        mask_dilation=_HAND_MASK_DILATION,
                        colour_match=_COLOUR_MATCH,
                        masks=sam_m,
                        in_place=True,
                    )
                    report_lines.append(
                        f"hand_{hi + 1}: detected {h_track['detected_count']}/{e_idx - s_idx}f  canvas={h_track['canvas'][0]}x{h_track['canvas'][1]}  denoise={hand_denoise:.2f}"
                    )
                    del ref_crops, sam_m, h_track
                    gc.collect()

        # ---- COMPACT CROPPED COMPARE VIDEO ----
        _send_progress(unique_id, "Merging range & building compare...", 0.94)
        fallback_ref = images[s_idx:e_idx, ..., :3] if not compare_pairs else work_range
        n_compare_rows = len(compare_pairs)
        compare_images = _build_crop_compare_video(
            compare_pairs, fallback_ref, work_range, tile_size=compare_tile_size
        )
        del compare_pairs, fallback_ref

        # ---- MERGE BACK TO FULL VIDEO (IN-PLACE ZERO-COPY) ----
        if is_full_range:
            full_out = work_range
        else:
            full_out = images if (images.shape[-1] == 3 and images.is_contiguous()) else images[..., :3].contiguous()
            n_r = int(work_range.shape[0])
            fade = max(0, min(_EDGE_FADE_FRAMES, n_r // 2))
            patch = work_range.to(full_out.device, full_out.dtype)
            if fade > 0:
                lead = fade if s_idx > 0 else 0
                trail = fade if e_idx < total_B else 0
                if lead > 0:
                    a_l = torch.linspace(0.0, 1.0, lead + 2, device=full_out.device, dtype=full_out.dtype)[1:-1].view(-1, 1, 1, 1)
                    full_out[s_idx : s_idx + lead].mul_(1.0 - a_l).add_(patch[:lead] * a_l)
                mid_s = s_idx + lead
                mid_e = e_idx - trail
                if mid_e > mid_s:
                    full_out[mid_s:mid_e].copy_(patch[lead : n_r - trail])
                if trail > 0:
                    a_r = torch.linspace(1.0, 0.0, trail + 2, device=full_out.device, dtype=full_out.dtype)[1:-1].view(-1, 1, 1, 1)
                    full_out[e_idx - trail : e_idx].mul_(1.0 - a_r).add_(patch[n_r - trail :] * a_r)
            else:
                full_out[s_idx:e_idx].copy_(patch)
            del patch, work_range
            gc.collect()
        report_lines.append(
            f"compare: cropped {n_compare_rows} row(s) {compare_images.shape[2]}x{compare_images.shape[1]} ({compare_images.shape[0]}f)"
        )
        report = "\n".join(report_lines)
        print("[H3-Refiner]\n" + report)
        _send_progress(unique_id, "Completed", 1.0)
        return (full_out, audio, compare_images, preview, float(fps), report)


NODE_CLASS_MAPPINGS = {
    "ComfyUIH3Refiner": ComfyUIH3Refiner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUIH3Refiner": "ComfyUI-H3-Refiner",
}
