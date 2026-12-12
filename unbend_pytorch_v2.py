#!/usr/bin/env python3
"""
unbend_pytorch_v2_fast.py

Standalone PyTorch reimplementation of the core motion-correction and
patch-based distortion-correction path in unbend.cpp.

This version follows the supplied cubicspline/bicubicspline/MovieFrameSpline
and Image::Distortion implementations, including explicit ghost-control
boundaries, dose-coordinate temporal splines, continuous CC-map refinement,
and cisTEM-style forward scan-line distortion resampling.

This build adds a read-only TIFF memory map, optional reuse of preprocessed
CUDA TIFF frames at bin 1, and an optional CuPy/NVRTC implementation of the
cisTEM forward warp. Use --no-reuse-frames for streaming and --no-cuda-warp
for PyTorch-only warping. It does not change the orientation of any gain file.

The low-memory path keeps the algorithm unchanged while streaming the largest
FFT/correlation/shift operations in small frame batches.  Patch alignment and
R1 patch_pix generation use the same source-stack order as unbend.cpp: raw
frames are full-frame Fourier-shifted first and then Fourier-resampled to the
output size before patch clipping.  The final raw-domain correction likewise
applies the global Fourier shift before local Image::Distortion-style warping.
The spline R1 residual-refinement path follows unbend.cpp more strictly: it
regenerates the zero-padded patch_pix stack, applies the fitted R0 spline
shifts to that patch stack, generates 32x32 leave-one-out CC maps with the
original coarse-search B-factor, converts them to interpolating bicubic
coefficients, and optimizes the R1 controls on those continuous CC surfaces.

Dependencies:
    numpy
    cupy             # optional fused CUDA scan-line interpolation
    torch
    mrcfile
    tifffile          # TIFF metadata and CPU decode fallback
    imagecodecs       # EER CPU decode and compressed TIFF fallback
    nvidia-nvimgcodec-cu12[nvtiff]  # optional nvTIFF GPU decode (CUDA 12)

Supported input:
    2-D MRC image, 3-D MRC movie stack (Z, Y, X), or TIFF movie stack
    (.tif/.tiff). Multi-page TIFF stacks are read frame-by-frame. On CUDA,
    nvTIFF GPU decoding is attempted first and automatically falls back to
    tifffile/imagecodecs if unavailable, unsupported, or out of GPU memory.
    EER (.eer/.ecc): TIFF-container 7-bit EER (65001 and 65002), rendered
    at physical or 2x resolution into grouped frames. EER decoding uses
    imagecodecs on CPU, independently of the ordinary TIFF nvTIFF backend.
    Grouped counts can be streamed or cached in CPU/GPU memory; gain is applied
    after grouping, without any added image/gain flips. Dose and frame-selection
    options refer to the grouped frames. --pixel-size is the rendered input
    pixel size, as for TIFF; --eer-pixel-size-mode physical accepts the physical
    detector pixel size explicitly (compatibility with EER support version 1.0.0).

Batch and multi-GPU input:
    Quote a file glob such as "*.tif" and use an output directory. One
    persistent spawned worker is bound to each selected GPU, and each worker
    processes one complete movie stack at a time. Worker startup is serialized
    so separate processes never import PyTorch from NFS simultaneously.

Not supported without extra decoders:
    Legacy non-TIFF EER, 8-bit EER (65000), 4x EER rendering, and DM4 references.

The implementation keeps the original algorithmic structure:
  1. dark/gain correction, optional outlier replacement and anisotropic
     magnification correction;
  2. Fourier binning and iterative full-frame correlation alignment;
  3. patch alignment;
  4. linear, quadratic, or tensor cubic B-spline motion-field fitting;
  5. nonlinear frame resampling;
  6. cisTEM-compatible exposure weighting and optional noise-power restore.
"""

from __future__ import annotations

import argparse
import binascii
import gc
import glob
import math
import multiprocessing as mp
import os
import queue
import struct
import sys
import time
import traceback
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F


Tensor = torch.Tensor
EPS = 1.0e-12
_LOG_PREFIX = ""
EER_SUPPORT_VERSION = "1.0.1"
_EER_IMAGECODECS = None


def set_log_prefix(prefix: str) -> None:
    """Set a process-local prefix so concurrent worker logs remain readable."""
    global _LOG_PREFIX
    _LOG_PREFIX = str(prefix)


def log(message: str) -> None:
    print(f"{_LOG_PREFIX}{message}", flush=True)


def odd_at_least(value: int, minimum: int = 3) -> int:
    value = max(int(value), minimum)
    return value if value % 2 == 1 else value + 1


def round_nearest(value: float) -> int:
    return int(math.floor(value + 0.5))


def available_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return torch.device(requested)


def torch_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def release_memory(device: torch.device) -> None:
    """Return cached CUDA blocks to the allocator after large tensors are deleted."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def is_tiff_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".tif", ".tiff"}


def is_eer_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".eer", ".ecc"}


def _import_tifffile():
    try:
        import tifffile  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TIFF input requires tifffile. Install TIFF support with:\n"
            "    pip install tifffile imagecodecs\n"
            "imagecodecs is needed for many compressed TIFF movies."
        ) from exc
    return tifffile


def _decode_tiff_array(read_callable, path: str | Path) -> np.ndarray:
    try:
        return np.asarray(read_callable())
    except Exception as exc:
        raise RuntimeError(
            f"Could not decode TIFF data from {path}. If the TIFF is compressed, install imagecodecs:\n"
            "    pip install imagecodecs\n"
            f"Original decoder error: {exc}"
        ) from exc


def read_reference_image(
    path: Optional[str], expected_shape: Optional[Tuple[int, int]]
) -> Optional[np.ndarray]:
    if not path:
        return None
    ref_path = Path(path)
    if is_tiff_path(ref_path) or ref_path.suffix.lower() == ".gain":
        tifffile = _import_tifffile()
        with tifffile.TiffFile(str(ref_path)) as tif:
            if len(tif.pages) > 1 and len(tif.pages[0].shape) == 2:
                arr = _decode_tiff_array(lambda: tif.pages[0].asarray(), ref_path)
            else:
                arr = _decode_tiff_array(lambda: tif.asarray(), ref_path)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
        if arr.ndim != 2 or (expected_shape is not None and tuple(arr.shape) != expected_shape):
            raise ValueError(f"Reference {path} has shape {arr.shape}; expected {expected_shape}")
        return np.asarray(arr, dtype=np.float32)

    with mrcfile.open(str(ref_path), permissive=True) as mrc:
        arr = np.asarray(mrc.data)
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f"Reference {path} must contain one image, got shape {arr.shape}")
            arr = arr[0]
        if arr.ndim != 2 or (expected_shape is not None and tuple(arr.shape) != expected_shape):
            raise ValueError(f"Reference {path} has shape {arr.shape}; expected {expected_shape}")
        return np.asarray(arr, dtype=np.float32)


def _import_eer_imagecodecs():
    """Check the actual native decoder API, not just the package version."""
    global _EER_IMAGECODECS
    if _EER_IMAGECODECS is not None:
        return _EER_IMAGECODECS
    try:
        import imagecodecs  # type: ignore

        if not imagecodecs.EER.available:
            raise RuntimeError("this imagecodecs build has no EER codec")
        # Published EER format example, also used in imagecodecs' own tests.
        # Check both corrected subpixel placement and additive uint16 output.
        sample = b"\x03\x1b\xfc\xb1\x35\xfb"
        probe = np.zeros((40, 32), dtype=np.uint16)
        for _ in range(2):
            imagecodecs.eer_decode(sample, probe.shape, 7, 1, 1, superres=1, out=probe)
        coords = ((0, 7), (3, 3), (29, 18), (39, 14))
        if int(probe.sum()) != 8 or any(probe[y, x] != 2 for y, x in coords):
            raise RuntimeError("EER decoder failed the subpixel/accumulation compatibility check")
    except Exception as exc:
        raise RuntimeError(
            "EER input requires imagecodecs with corrected super-resolution and additive "
            "uint16 decoding (2025.11.11 or newer). Install a version compatible with "
            "your Python/NumPy environment. Ordinary TIFF nvTIFF support cannot decode EER. "
            f"Original error: {exc}"
        ) from exc
    _EER_IMAGECODECS = imagecodecs
    return imagecodecs


class EERMovieReader:
    """Index TIFF-container EER; decode raw bitstreams directly into grouped counts.

    No dense hardware-frame stack is created. Raw strips belonging to one
    hardware frame are concatenated before calling the native CPU decoder.
    This also avoids depending on tifffile's version-specific superres API.
    """

    def __init__(self, filename: str, grouping: int = 40, upsampling: int = 1,
                 remainder: str = "drop") -> None:
        if not 1 <= grouping <= 65535:
            raise ValueError("--eer-grouping must be between 1 and 65535")
        if upsampling not in (1, 2):
            raise ValueError("--eer-upsampling must be 1 or 2; 4x rendering is not supported")
        if remainder not in ("drop", "error"):
            raise ValueError("--eer-remainder must be drop or error")
        self.filename = filename
        self.grouping = grouping
        self.upsampling = upsampling
        self._fh = None
        self._frames: list[Tuple[int, Tuple[int, ...], Tuple[int, ...]]] = []
        tifffile = _import_tifffile()
        file_size = os.path.getsize(filename)
        try:
            tif = tifffile.TiffFile(filename)
        except Exception as exc:
            raise ValueError(
                f"Cannot open {filename} as TIFF-container EER. Legacy non-TIFF EER "
                "is not supported; convert it with a compatible external reader."
            ) from exc
        skipped_integrated = 0
        signature = None
        with tif:
            if tif.byteorder != "<":
                raise ValueError("EER decoding currently requires a little-endian TIFF container")
            for page_index, page in enumerate(tif.pages):
                compression = int(page.compression)
                if page_index == 0 and compression == 1:
                    skipped_integrated = 1
                    continue
                if compression == 65000:
                    raise ValueError(
                        "8-bit EER compression 65000 is not supported by this build: its "
                        "overflow-code layout differs from the imagecodecs decoder. "
                        "Convert with a compatible RELION reader first."
                    )
                if compression not in (65001, 65002):
                    raise ValueError(f"EER page {page_index}: unsupported compression {compression}")
                width, height = int(page.imagewidth), int(page.imagelength)
                if width <= 0 or height <= 0 or page.is_tiled:
                    raise ValueError(f"EER page {page_index}: expected a positive-size stripped image")
                if (int(page.bitspersample) != 1 or int(page.samplesperpixel) != 1
                        or int(page.fillorder) != 1 or int(page.predictor) != 1):
                    raise ValueError(f"EER page {page_index}: unsupported sample/bit-order/predictor layout")
                if compression == 65001:
                    skipbits, horzbits, vertbits = 7, 2, 2
                else:
                    skipbits = self._tag_int(page, 65007)
                    horzbits = self._tag_int(page, 65008)
                    # Early prototypes may omit the vertical-depth tag.
                    vertbits = self._tag_int(page, 65009, default=horzbits)
                if skipbits != 7 or horzbits != vertbits or horzbits not in (1, 2):
                    raise ValueError(
                        f"EER page {page_index}: unsupported encoding "
                        f"{skipbits}+{horzbits}+{vertbits}; expected 7+2+2 or 7+1+1"
                    )
                current = (width, height, compression, skipbits, horzbits, vertbits)
                if signature is None:
                    signature = current
                elif current != signature:
                    raise ValueError("EER hardware frames have inconsistent dimensions or encoding")
                offsets = tuple(int(v) for v in page.dataoffsets)
                bytecounts = tuple(int(v) for v in page.databytecounts)
                if not offsets or len(offsets) != len(bytecounts):
                    raise ValueError(f"EER page {page_index}: invalid strip index")
                for offset, count in zip(offsets, bytecounts):
                    if offset < 0 or count <= 0 or offset + count > file_size:
                        raise ValueError(f"EER page {page_index}: strip extends outside the file")
                if sum(bytecounts) % 2:
                    raise ValueError(f"EER page {page_index}: odd-length EER payload is unsupported")
                self._frames.append((page_index, offsets, bytecounts))
        if signature is None or not self._frames:
            raise ValueError("EER file contains no supported hardware frames")
        (self.physical_width, self.physical_height, self.compression,
         self.skipbits, self.horzbits, self.vertbits) = signature
        self.width = self.physical_width * upsampling
        self.height = self.physical_height * upsampling
        self.raw_n_frames = len(self._frames)
        self.n_frames, self.dropped_frames = divmod(self.raw_n_frames, grouping)
        if self.n_frames == 0:
            raise ValueError(
                f"EER has {self.raw_n_frames} hardware frames, fewer than --eer-grouping {grouping}"
            )
        if self.dropped_frames and remainder == "error":
            raise ValueError(
                f"EER has {self.dropped_frames} leftover hardware frames; choose a grouping "
                "that divides the count or explicitly use --eer-remainder drop"
            )
        self.codec = _import_eer_imagecodecs()
        self._fh = open(filename, "rb")
        log(
            f"EER: {self.raw_n_frames} hardware frames -> {self.n_frames} grouped frames "
            f"({grouping} per frame), {self.width}x{self.height}, {upsampling}x rendering"
        )
        log("EER decoder: CPU imagecodecs; TIFF container: tifffile; no image/gain flips")
        if skipped_integrated:
            log("  EER: excluded the first integrated TIFF image from the hardware-frame index")
        if self.dropped_frames:
            log(f"  EER: dropping {self.dropped_frames} trailing hardware frames (--eer-remainder drop)")

    @staticmethod
    def _tag_int(page, code: int, default: Optional[int] = None) -> int:
        tag = page.tags.get(code)
        if tag is None:
            if default is not None:
                return default
            raise ValueError(f"EER page {page.index}: missing required tag {code}")
        value = tag.value
        if isinstance(value, (tuple, list)):
            if len(value) != 1:
                raise ValueError(f"EER page {page.index}: tag {code} must contain one value")
            value = value[0]
        return int(value)

    def render_group(self, index: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        if not 0 <= index < self.n_frames:
            raise IndexError(index)
        if self._fh is None:
            raise RuntimeError("EER reader is closed")
        shape = (self.height, self.width)
        if out is None:
            out = np.zeros(shape, dtype=np.uint16)
        else:
            if out.shape != shape or out.dtype != np.uint16 or not out.flags.c_contiguous:
                raise ValueError("EER output must be a contiguous uint16 array at the rendered size")
            out.fill(0)
        start = index * self.grouping
        for raw_index in range(start, start + self.grouping):
            page_index, offsets, bytecounts = self._frames[raw_index]
            strips = []
            for offset, count in zip(offsets, bytecounts):
                self._fh.seek(offset)
                data = self._fh.read(count)
                if len(data) != count:
                    raise ValueError(f"EER page {page_index}: truncated strip while reading")
                strips.append(data)
            payload = strips[0] if len(strips) == 1 else b"".join(strips)
            try:
                self.codec.eer_decode(
                    payload, shape, self.skipbits, self.horzbits, self.vertbits,
                    superres=self.upsampling - 1, out=out,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"EER decode failed in hardware frame {raw_index + 1} "
                    f"(TIFF page {page_index}, grouped frame {index + 1}): {exc}"
                ) from exc
        # Each supported hardware frame has at most one event per physical
        # pixel. grouping <= 65535 therefore bounds uint16 accumulation.
        return out

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_eer_gain(path: Optional[str], reader: EERMovieReader,
                  mode: str = "multiply") -> Optional[np.ndarray]:
    """Prepare a grouped-frame gain, without changing any axis orientation."""
    if mode not in ("multiply", "relion"):
        raise ValueError("--eer-gain-mode must be multiply or relion")
    gain = read_reference_image(path, None)
    if gain is None:
        return None
    if not np.isfinite(gain).all() or (gain < 0).any() or not (gain > 0).any():
        raise ValueError("EER gain must be finite, nonnegative, and contain positive pixels")
    physical = (reader.physical_height, reader.physical_width)
    rendered = (reader.height, reader.width)
    if gain.shape == rendered:
        gain = gain.copy()
    elif reader.upsampling == 2 and gain.shape == physical:
        gain = np.repeat(np.repeat(gain, 2, axis=0), 2, axis=1)
    elif (mode == "relion" and reader.upsampling == 1
          and gain.shape == (physical[0] * 2, physical[1] * 2)):
        # Match RELION's size reduction before the normalized reciprocal.
        gain = gain.reshape(physical[0], 2, physical[1], 2).sum(axis=(1, 3))
    else:
        raise ValueError(
            f"EER gain {path} has shape {gain.shape}; expected {rendered}"
            + (f" or physical detector shape {physical}" if reader.upsampling == 2 else "")
            + ". A 2x reference can be reduced for 1x rendering with --eer-gain-mode relion."
        )
    if mode == "relion" and Path(str(path)).suffix.lower() != ".gain":
        positive = gain > 0
        mean = float(gain.mean(dtype=np.float64))
        gain[positive] = mean / gain[positive]
        log("EER gain: normalized reciprocal (RELION MRC convention), applied after grouping")
    else:
        log("EER gain: multiplication, applied after grouping")
    if not np.isfinite(gain).all():
        raise ValueError("EER gain conversion produced non-finite values")
    return np.asarray(gain, dtype=np.float32)


def replace_eer_gain_defects(image: Tensor, bad: Tensor) -> Tensor:
    """Fill zero-gain pixels from valid neighbours after frame grouping/gain.

    This deterministic interpolation is separate from the retained cisTEM
    intensity-outlier operation; it is not RELION's random defect replacement.
    """
    valid = ~bad
    weights = valid.to(image.dtype)[None, None]
    values = torch.where(valid, image, torch.zeros_like(image))[None, None]
    result = image.clone()
    remaining = bad.clone()
    for kernel in (3, 5, 9, 17):
        counts = F.avg_pool2d(weights, kernel, stride=1, padding=kernel // 2)[0, 0]
        sums = F.avg_pool2d(values, kernel, stride=1, padding=kernel // 2)[0, 0]
        usable = remaining & (counts > 0)
        result = torch.where(usable, sums / counts.clamp_min(EPS), result)
        remaining = remaining & ~usable
        if not bool(remaining.any()):
            break
    if bool(remaining.any()):
        result = torch.where(remaining, image[valid].mean(), result)
    return result


def infer_mrc_pixel_size(mrc: mrcfile.mrcfile.MrcFile) -> Optional[float]:
    try:
        vx = float(mrc.voxel_size.x)
        vy = float(mrc.voxel_size.y)
        if vx > 0 and vy > 0:
            return 0.5 * (vx + vy)
    except Exception:
        pass
    return None


def edge_mean(image: Tensor) -> Tensor:
    if image.ndim != 2:
        raise ValueError("edge_mean expects a 2-D tensor")
    if image.shape[0] < 2 or image.shape[1] < 2:
        return image.mean()
    return torch.cat((image[0], image[-1], image[1:-1, 0], image[1:-1, -1])).mean()


def replace_outliers_with_local_mean(image: Tensor, sigma_threshold: float = 12.0) -> Tensor:
    """cisTEM ReplaceOutliersWithMean: replace by the ORIGINAL whole-frame mean.

    The historical function name is retained so all callers remain unchanged.
    Mean and population sigma include every pixel before any replacement; this
    is a single pass, not a 3x3 average, a masked mean, or iterative clipping.
    """
    mean = image.mean()
    sigma = image.std(unbiased=False)
    upper = mean + sigma_threshold * sigma
    lower = mean - sigma_threshold * sigma
    bad = (image > upper) | (image < lower)
    return torch.where(bad, mean, image)


def make_magnification_grid(
    height: int,
    width: int,
    angle_degrees: float,
    major_scale: float,
    minor_scale: float,
    device: torch.device,
) -> Tensor:
    """Create a backward sampling grid for anisotropic magnification correction."""
    if major_scale <= 0 or minor_scale <= 0:
        raise ValueError("Magnification scales must be positive")
    theta = math.radians(angle_degrees)
    c, s = math.cos(theta), math.sin(theta)
    rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float32, device=device)
    scale = torch.diag(torch.tensor([major_scale, minor_scale], dtype=torch.float32, device=device))
    matrix = rotation @ scale @ rotation.T

    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    points = torch.stack((xx - cx, yy - cy), dim=-1)
    source = points @ matrix.T
    sx = source[..., 0] + cx
    sy = source[..., 1] + cy
    gx = 2.0 * sx / max(width - 1, 1) - 1.0
    gy = 2.0 * sy / max(height - 1, 1) - 1.0
    return torch.stack((gx, gy), dim=-1)[None]


def apply_grid_with_mean_fill(image: Tensor, grid: Tensor) -> Tensor:
    fill = edge_mean(image)
    centered = image - fill
    warped = F.grid_sample(
        centered[None, None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]
    return warped + fill


def _looks_like_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    message = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "out of memory",
        "cuda_error_out_of_memory",
        "allocator failure",
        "memory allocation failed",
        "failed to allocate",
    )
    return any(marker in message for marker in markers)


class MovieSource:
    """MRC, TIFF, or grouped EER movie with on-demand preprocessing.

    MRC files are memory-mapped through mrcfile. TIFF metadata and the CPU
    fallback are handled by tifffile/imagecodecs. For ordinary multi-page
    grayscale TIFF movies on a CUDA device, the optional nvImageCodec Python
    frontend is used with a GPU_ONLY backend, which dispatches TIFF decoding to
    nvTIFF. The decoded image is transferred to PyTorch through DLPack without a
    host copy. Any initialization/decode error, including CUDA OOM, disables the
    GPU TIFF decoder for the rest of the run and retries the frame on CPU.
    """

    def __init__(
        self,
        filename: str,
        device: torch.device,
        gain_filename: Optional[str] = None,
        dark_filename: Optional[str] = None,
        replace_outliers: bool = True,
        magnification_angle: float = 0.0,
        magnification_major: float = 1.0,
        magnification_minor: float = 1.0,
        tiff_decoder: str = "auto",
        eer_grouping: int = 40,
        eer_upsampling: int = 1,
        eer_remainder: str = "drop",
        eer_cache: str = "stream",
        eer_gain_mode: str = "multiply",
    ) -> None:
        ext = Path(filename).suffix.lower()
        if ext == ".dm4":
            raise ValueError(f"{ext} input is not supported. Convert the movie to MRC or TIFF first.")
        if tiff_decoder not in {"auto", "nvtiff", "cpu"}:
            raise ValueError("tiff_decoder must be one of: auto, nvtiff, cpu")

        self.filename = filename
        self.device = device
        self.kind = "eer" if is_eer_path(filename) else ("tiff" if is_tiff_path(filename) else "mrc")
        self._mrc = None
        self._tiff = None
        self._eer: Optional[EERMovieReader] = None
        self._eer_stack_cache: Optional[np.ndarray | Tensor] = None
        self._eer_cache_initialized = False
        self._eer_cache_requested = eer_cache
        self._eer_cache_active = "stream"
        self._eer_bad_gain: Optional[Tensor] = None
        self.eer_upsampling = eer_upsampling if self.kind == "eer" else 1
        if self.kind == "eer" and eer_cache not in ("stream", "cpu", "gpu"):
            raise ValueError("--eer-cache must be stream, cpu or gpu")
        self._tiff_mode = ""
        self._tiff_series = None
        self._tiff_stack_cache: Optional[np.ndarray] = None
        self._tiff_frame_axis = 0
        self._tiff_y_axis = 1
        self._tiff_x_axis = 2
        self.header_pixel_size: Optional[float] = None

        self._tiff_decoder_requested = tiff_decoder
        self._tiff_backend = "cpu"
        self._nvimgcodec = None
        self._nv_mapping = None
        self._nv_decoder = None
        self._nv_codestream = None
        self._nv_decode_params = None
        self._nvtiff_frame_cache: dict[int, Tensor] = {}

        if self.kind == "eer":
            self._eer = EERMovieReader(filename, eer_grouping, eer_upsampling, eer_remainder)
            self.n_frames = self._eer.n_frames
            self.height, self.width = self._eer.height, self._eer.width
            self._shape = (self.n_frames, self.height, self.width)
        elif self.kind == "mrc":
            self._mrc = mrcfile.mmap(filename, mode="r", permissive=True)
            data = self._mrc.data
            if data.ndim == 2:
                self._shape = (1, int(data.shape[0]), int(data.shape[1]))
            elif data.ndim == 3:
                self._shape = tuple(int(v) for v in data.shape)
            else:
                raise ValueError(f"Input MRC must be 2-D or 3-D, got shape {data.shape}")
            self.n_frames, self.height, self.width = self._shape
            self.header_pixel_size = infer_mrc_pixel_size(self._mrc)
        else:
            # tifffile is retained even when nvTIFF is used: it provides robust
            # layout metadata and is the mandatory automatic CPU fallback.
            tifffile = _import_tifffile()
            self._tiff = tifffile.TiffFile(filename)
            if len(self._tiff.pages) == 0:
                raise ValueError(f"TIFF file {filename} contains no pages")
            first_page = self._tiff.pages[0]
            first_shape = tuple(int(v) for v in first_page.shape)
            if len(self._tiff.pages) > 1 and len(first_shape) == 2:
                self._tiff_mode = "pages"
                self.n_frames = int(len(self._tiff.pages))
                self.height, self.width = first_shape
            else:
                self._tiff_series = self._tiff.series[0]
                shape = tuple(int(v) for v in self._tiff_series.shape)
                axes = getattr(self._tiff_series, "axes", "") or ""
                if len(shape) == 2:
                    self._tiff_mode = "single2d"
                    self.n_frames, self.height, self.width = 1, shape[0], shape[1]
                elif len(shape) == 3 and "Y" in axes and "X" in axes:
                    y_axis = axes.index("Y")
                    x_axis = axes.index("X")
                    frame_axes = [i for i in range(3) if i not in (y_axis, x_axis)]
                    if len(frame_axes) != 1 or axes[frame_axes[0]] == "S":
                        raise ValueError(
                            f"Unsupported TIFF series axes {axes!r} with shape {shape}. "
                            "Expected a movie stack with one non-spatial frame axis and Y/X axes."
                        )
                    self._tiff_mode = "series3d"
                    self._tiff_frame_axis = frame_axes[0]
                    self._tiff_y_axis = y_axis
                    self._tiff_x_axis = x_axis
                    self.n_frames = shape[self._tiff_frame_axis]
                    self.height = shape[self._tiff_y_axis]
                    self.width = shape[self._tiff_x_axis]
                    log(
                        "  note: TIFF is stored as a single shaped series; tifffile may decode "
                        "the whole stack once and cache it for frame access"
                    )
                elif len(shape) == 3 and shape[-2] > 1 and shape[-1] > 1 and shape[0] > 1:
                    # Fallback for simple shaped stacks without useful axes metadata.
                    self._tiff_mode = "series3d"
                    self._tiff_frame_axis = 0
                    self._tiff_y_axis = 1
                    self._tiff_x_axis = 2
                    self.n_frames, self.height, self.width = shape
                    log(
                        "  note: TIFF has no explicit frame/Y/X axes; interpreting shape "
                        f"{shape} as (frames, height, width)"
                    )
                else:
                    raise ValueError(
                        f"Unsupported TIFF layout in {filename}: series shape {shape}, "
                        f"axes {axes!r}, first page shape {first_shape}"
                    )
            self._shape = (int(self.n_frames), int(self.height), int(self.width))

        expected = (self.height, self.width)
        try:
            gain_np = (read_eer_gain(gain_filename, self._eer, eer_gain_mode)
                       if self._eer is not None else read_reference_image(gain_filename, expected))
            dark_np = read_reference_image(dark_filename, expected)
        except Exception:
            self.close()
            raise
        self.gain = None if gain_np is None else torch.as_tensor(gain_np.copy(), device=self.device)
        self.dark = None if dark_np is None else torch.as_tensor(dark_np.copy(), device=self.device)
        if self._eer is not None and gain_np is not None and bool((gain_np == 0).any()):
            self._eer_bad_gain = torch.as_tensor(gain_np == 0, device=self.device)
            log(f"EER gain: {int((gain_np == 0).sum())} zero-gain pixels will be interpolated after grouping")
        self.replace_outliers = replace_outliers
        self.mag_angle = magnification_angle
        self.mag_major = magnification_major
        self.mag_minor = magnification_minor
        self.mag_grid: Optional[Tensor] = None
        if (
            abs(self.mag_angle) > 1.0e-8
            or abs(self.mag_major - 1.0) > 1.0e-8
            or abs(self.mag_minor - 1.0) > 1.0e-8
        ):
            self.mag_grid = make_magnification_grid(
                self.height,
                self.width,
                self.mag_angle,
                self.mag_major,
                self.mag_minor,
                self.device,
            )

        if self.kind == "tiff":
            self._initialize_nvtiff_backend()

    @property
    def tiff_backend(self) -> str:
        return self._tiff_backend

    @property
    def eer_cache_mode(self) -> str:
        return self._eer_cache_active

    def _initialize_eer_cache(self) -> None:
        if self._eer_cache_initialized or self._eer is None:
            return
        self._eer_cache_initialized = True
        mode = self._eer_cache_requested
        if mode == "stream":
            log("EER storage: streaming grouped frames (no dense hardware-frame stack)")
            return
        if mode == "gpu" and self.device.type != "cuda":
            log("EER GPU cache requested on a non-CUDA device; falling back to streaming")
            return
        size_gib = math.prod(self._shape) * 2 / (1024 ** 3)
        log(f"EER storage: preparing {mode.upper()} uint16 grouped-frame cache ({size_gib:.3f} GiB)")
        allocation_failed = False
        try:
            if mode == "gpu":
                self._eer_stack_cache = torch.empty(self._shape, dtype=torch.uint16, device=self.device)
            else:
                self._eer_stack_cache = np.empty(self._shape, dtype=np.uint16)
            for index in range(self.n_frames):
                if mode == "cpu":
                    self._eer.render_group(index, out=self._eer_stack_cache[index])
                else:
                    counts = self._eer.render_group(index)
                    self._eer_stack_cache[index].copy_(torch.from_numpy(counts))
                if (index + 1) % 10 == 0 or index + 1 == self.n_frames:
                    log(f"  cached EER grouped frame {index + 1}/{self.n_frames}")
            self._eer_cache_active = mode
        except (MemoryError, RuntimeError) as exc:
            if not isinstance(exc, MemoryError) and not _looks_like_cuda_oom(exc):
                raise
            allocation_failed = True
            self._eer_stack_cache = None
            log(f"EER cache could not fit in memory; falling back to streaming: {exc}")
        # Release outside the exception handler, after tracebacks are detached.
        if allocation_failed:
            gc.collect()
            release_memory(self.device)

    def _eer_frame(self, index: int) -> Tensor:
        assert self._eer is not None
        self._initialize_eer_cache()
        if isinstance(self._eer_stack_cache, Tensor):
            # Never let gain, mean removal or downstream in-place alignment
            # mutate the reusable, uncorrected count cache.
            return self._eer_stack_cache[index].to(dtype=torch.float32, copy=True)
        if self._eer_stack_cache is not None:
            counts = self._eer_stack_cache[index]
        else:
            counts = self._eer.render_group(index)
        return self._cpu_array_to_device_tensor(counts, index)

    def _initialize_nvtiff_backend(self) -> None:
        if self._tiff_decoder_requested == "cpu":
            log("TIFF decoder: CPU tifffile/imagecodecs (--tiff-decoder cpu)")
            return
        if self.device.type != "cuda":
            log("TIFF decoder: CPU tifffile/imagecodecs (processing device is not CUDA)")
            return
        if self._tiff_mode not in {"pages", "single2d"}:
            log(
                "TIFF decoder: CPU tifffile/imagecodecs; nvTIFF is not enabled for "
                f"the shaped-series layout {self._tiff_mode!r}"
            )
            return

        try:
            from nvidia import nvimgcodec  # type: ignore
        except Exception as exc:
            log(
                "WARNING: nvTIFF GPU decoding is unavailable; using CPU "
                "tifffile/imagecodecs. Install the CUDA-matched package, e.g.\n"
                "         pip install 'nvidia-nvimgcodec-cu12[nvtiff]'\n"
                f"         Import error: {type(exc).__name__}: {exc}"
            )
            return

        try:
            device_id = self.device.index
            if device_id is None:
                device_id = torch.cuda.current_device()
            gpu_only = nvimgcodec.BackendKind.GPU_ONLY
            # Current nvImageCodec releases require Backend objects. The enum
            # fallback keeps compatibility with older beta Python bindings.
            try:
                backend = nvimgcodec.Backend(gpu_only)
                self._nv_decoder = nvimgcodec.Decoder(
                    device_id=int(device_id),
                    max_num_cpu_threads=1,
                    backends=[backend],
                )
            except (AttributeError, TypeError):
                self._nv_decoder = nvimgcodec.Decoder(
                    device_id=int(device_id),
                    max_num_cpu_threads=1,
                    backends=[gpu_only],
                )
            # Avoid the per-strip file reads of the filename backend on
            # multi-page LZW movies. The mapping is read-only and process-local.
            try:
                self._nv_mapping = np.memmap(self.filename, dtype=np.uint8, mode="r")
                self._nv_codestream = nvimgcodec.CodeStream(self._nv_mapping)
            except (OSError, ValueError, TypeError, RuntimeError, MemoryError):
                self._nv_mapping = None
                self._nv_codestream = nvimgcodec.CodeStream(self.filename)
            available_images = getattr(self._nv_codestream, "num_images", None)
            if available_images is not None and int(available_images) < self.n_frames:
                raise RuntimeError(
                    f"nvImageCodec sees only {int(available_images)} image(s), but "
                    f"tifffile reports {self.n_frames} movie frame(s)"
                )
            unchanged = getattr(
                nvimgcodec.ColorSpec,
                "UNCHANGED",
                nvimgcodec.ColorSpec.UNKNOWN,
            )
            self._nv_decode_params = nvimgcodec.DecodeParams(
                apply_exif_orientation=False,
                allow_any_depth=True,
                color_spec=unchanged,
            )
            self._nvimgcodec = nvimgcodec
            self._tiff_backend = "nvtiff"

            # Decode frame 0 once as an early capability/OOM probe. The tensor is
            # cached and consumed by the first call to frame(0), so no work is lost.
            self._nvtiff_frame_cache[0] = self._decode_nvtiff_frame(0)
            log("TIFF decoder: nvTIFF GPU via nvImageCodec (GPU_ONLY; CPU fallback enabled)")
        except Exception as exc:
            self._switch_tiff_to_cpu(exc, frame_index=0, during_initialization=True)

    def _switch_tiff_to_cpu(
        self,
        exc: BaseException,
        frame_index: int,
        during_initialization: bool = False,
    ) -> None:
        oom = _looks_like_cuda_oom(exc)
        phase = "initialization/probe" if during_initialization else f"frame {frame_index + 1}"
        if oom:
            log(
                "WARNING: nvTIFF GPU decoding ran out of CUDA memory during "
                f"{phase}. Releasing nvTIFF resources and automatically switching "
                "all remaining TIFF reads to CPU tifffile/imagecodecs."
            )
        else:
            log(
                "WARNING: nvTIFF GPU decoding failed during "
                f"{phase}; automatically switching all remaining TIFF reads to "
                "CPU tifffile/imagecodecs.\n"
                f"         {type(exc).__name__}: {exc}"
            )

        self._tiff_backend = "cpu"
        self._nvtiff_frame_cache.clear()
        self._nv_decode_params = None
        self._nv_codestream = None
        self._nv_decoder = None
        self._nvimgcodec = None
        self._nv_mapping = None
        if self.device.type == "cuda":
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        gc.collect()
        release_memory(self.device)

    def close(self) -> None:
        self._eer_stack_cache = None
        if self._eer is not None:
            self._eer.close()
        self._nvtiff_frame_cache.clear()
        self._nv_decode_params = None
        self._nv_codestream = None
        self._nv_decoder = None
        self._nvimgcodec = None
        self._nv_mapping = None
        if self._mrc is not None:
            self._mrc.close()
        if self._tiff is not None:
            self._tiff.close()

    def __enter__(self) -> "MovieSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _tiff_frame_cpu(self, index: int) -> np.ndarray:
        if self._tiff is None:
            raise RuntimeError("TIFF file is not open")
        if self._tiff_mode == "pages":
            return _decode_tiff_array(lambda: self._tiff.pages[index].asarray(), self.filename)
        if self._tiff_mode == "single2d":
            if index != 0:
                raise IndexError(index)
            return _decode_tiff_array(lambda: self._tiff.asarray(), self.filename)
        if self._tiff_mode == "series3d":
            if self._tiff_stack_cache is None:
                assert self._tiff_series is not None
                arr = _decode_tiff_array(lambda: self._tiff_series.asarray(), self.filename)
                axes_order = (self._tiff_frame_axis, self._tiff_y_axis, self._tiff_x_axis)
                if axes_order != (0, 1, 2):
                    arr = np.moveaxis(arr, axes_order, (0, 1, 2))
                self._tiff_stack_cache = np.asarray(arr)
            return self._tiff_stack_cache[index]
        raise RuntimeError(f"Unknown TIFF mode {self._tiff_mode!r}")

    def _decode_nvtiff_frame(self, index: int) -> Tensor:
        if self._nv_decoder is None or self._nv_codestream is None:
            raise RuntimeError("nvTIFF decoder is not initialized")
        try:
            substream = self._nv_codestream.get_sub_code_stream(image_idx=int(index))
        except TypeError:
            # Compatibility with nvImageCodec releases using a positional index.
            substream = self._nv_codestream.get_sub_code_stream(int(index))

        stream_ptr = int(torch.cuda.current_stream(self.device).cuda_stream)
        try:
            decoded = self._nv_decoder.decode(
                substream,
                params=self._nv_decode_params,
                cuda_stream=stream_ptr,
            )
        except TypeError:
            # Older bindings may not expose the cuda_stream keyword.
            decoded = self._nv_decoder.decode(substream, params=self._nv_decode_params)
        if decoded is None:
            raise RuntimeError("nvImageCodec returned None for this TIFF frame")

        if hasattr(decoded, "to_dlpack"):
            tensor = torch.utils.dlpack.from_dlpack(decoded.to_dlpack())
        else:
            tensor = torch.from_dlpack(decoded)

        if tensor.ndim == 3 and tensor.shape[-1] == 1:
            tensor = tensor[..., 0]
        elif tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim != 2:
            raise ValueError(
                "nvTIFF decoded a non-grayscale frame with shape "
                f"{tuple(tensor.shape)}; cryo-EM input must contain one channel"
            )
        if tuple(tensor.shape) != (self.height, self.width):
            raise ValueError(
                f"nvTIFF frame {index} has shape {tuple(tensor.shape)}; "
                f"expected {(self.height, self.width)}"
            )
        if tensor.device.type != "cuda":
            raise RuntimeError(
                f"GPU_ONLY nvTIFF decode unexpectedly returned a tensor on {tensor.device}"
            )
        expected_device = self.device.index
        if expected_device is None:
            expected_device = torch.cuda.current_device()
        if tensor.device.index != int(expected_device):
            raise RuntimeError(
                f"nvTIFF returned {tensor.device}, but processing uses cuda:{expected_device}"
            )
        # Keep the decoder's native row stride here. frame() converts directly
        # into one contiguous float32 tensor, avoiding an extra uint16 copy.
        return tensor

    def _tiff_frame_gpu(self, index: int) -> Tensor:
        cached = self._nvtiff_frame_cache.pop(index, None)
        if cached is not None:
            return cached
        return self._decode_nvtiff_frame(index)

    def _cpu_array_to_device_tensor(self, raw: np.ndarray, index: int) -> Tensor:
        arr = np.array(raw, dtype=np.float32, copy=True, order="C")
        if arr.ndim != 2:
            raise ValueError(
                f"Frame {index} from {self.filename} is not 2-D after decoding; "
                f"shape {arr.shape}"
            )
        return torch.as_tensor(arr, device=self.device)

    def frame(self, index: int, remove_mean: bool = True) -> Tensor:
        if not 0 <= index < self.n_frames:
            raise IndexError(index)

        if self.kind == "eer":
            image = self._eer_frame(index)
        elif self.kind == "mrc":
            assert self._mrc is not None
            raw = self._mrc.data if self._mrc.data.ndim == 2 else self._mrc.data[index]
            image = self._cpu_array_to_device_tensor(raw, index)
        elif self._tiff_backend == "nvtiff":
            retry_on_cpu = False
            raw_gpu: Optional[Tensor] = None
            try:
                raw_gpu = self._tiff_frame_gpu(index)
                image = raw_gpu.to(
                    dtype=torch.float32,
                    memory_format=torch.contiguous_format,
                )
                # nvImageCodec owns the DLPack storage. Keep it alive until
                # PyTorch's asynchronous conversion has finished on this stream.
                if image.data_ptr() == raw_gpu.data_ptr():
                    image = image.clone()
                torch.cuda.current_stream(self.device).synchronize()
                raw_gpu = None
            except Exception as exc:
                # Drop the DLPack tensor before destroying the decoder. The
                # actual CPU retry happens after leaving this except block so
                # the exception traceback cannot retain failed GPU buffers.
                raw_gpu = None
                self._switch_tiff_to_cpu(exc, frame_index=index)
                retry_on_cpu = True
            if retry_on_cpu:
                gc.collect()
                release_memory(self.device)
                try:
                    image = self._cpu_array_to_device_tensor(
                        self._tiff_frame_cpu(index), index
                    )
                except Exception as cpu_exc:
                    if self.device.type == "cuda" and _looks_like_cuda_oom(cpu_exc):
                        raise RuntimeError(
                            "nvTIFF was disabled and the frame was decoded on CPU, but "
                            "there is still not enough CUDA memory to transfer the "
                            "float32 processing frame. Free GPU memory, keep "
                            "--align-batch 1, or use a lower-memory processing setup."
                        ) from cpu_exc
                    raise
        else:
            image = self._cpu_array_to_device_tensor(self._tiff_frame_cpu(index), index)

        if self.dark is not None:
            image = image - self.dark
        if self.gain is not None:
            image = image * self.gain
        if self._eer_bad_gain is not None:
            image = replace_eer_gain_defects(image, self._eer_bad_gain)
        if self.replace_outliers:
            image = replace_outliers_with_local_mean(image)
        if self.mag_grid is not None:
            image = apply_grid_with_mean_fill(image, self.mag_grid)
        if remove_mean:
            image = image - image.mean()
        return image.contiguous()

def centered_fourier_resample(images: Tensor, out_height: int, out_width: int) -> Tensor:
    """Fourier crop/pad while preserving real-space pixel amplitudes."""
    single = images.ndim == 2
    if single:
        images = images[None]
    if images.ndim != 3:
        raise ValueError("centered_fourier_resample expects [H,W] or [N,H,W]")
    n, in_height, in_width = images.shape
    if (in_height, in_width) == (out_height, out_width):
        # Preserve the original no-op behavior: return the same tensor/view.
        return images[0] if single else images

    spectrum = torch.fft.fftshift(torch.fft.fft2(images), dim=(-2, -1))
    output = torch.zeros(
        (n, out_height, out_width), dtype=spectrum.dtype, device=images.device
    )

    copy_h = min(in_height, out_height)
    copy_w = min(in_width, out_width)
    in_y0 = (in_height - copy_h) // 2
    in_x0 = (in_width - copy_w) // 2
    out_y0 = (out_height - copy_h) // 2
    out_x0 = (out_width - copy_w) // 2
    output[:, out_y0 : out_y0 + copy_h, out_x0 : out_x0 + copy_w] = spectrum[
        :, in_y0 : in_y0 + copy_h, in_x0 : in_x0 + copy_w
    ]
    result = torch.fft.ifft2(torch.fft.ifftshift(output, dim=(-2, -1))).real
    result *= float(out_height * out_width) / float(in_height * in_width)
    return result[0] if single else result


def centered_fourier_resample_stack_chunked(
    images: Tensor,
    out_height: int,
    out_width: int,
    batch_size: int = 1,
    clone_if_same: bool = False,
) -> Tensor:
    """Low-memory stack wrapper around centered_fourier_resample.

    The numerical operation for each frame is unchanged; only execution order is
    streamed so a full complex FFT stack is never resident at once.
    """
    if images.ndim != 3:
        raise ValueError("centered_fourier_resample_stack_chunked expects [N,H,W]")
    n, in_height, in_width = images.shape
    if (in_height, in_width) == (out_height, out_width):
        return images.clone() if clone_if_same else images
    batch_size = max(1, int(batch_size))
    out = torch.empty((n, out_height, out_width), dtype=torch.float32, device=images.device)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out[start:end] = centered_fourier_resample(images[start:end], out_height, out_width)
    return out


def build_output_stack(
    movie: MovieSource,
    out_height: int,
    out_width: int,
    progress_every: int = 10,
) -> Tensor:
    stack = torch.empty(
        (movie.n_frames, out_height, out_width),
        dtype=torch.float32,
        device=movie.device,
    )
    for i in range(movie.n_frames):
        frame = movie.frame(i, remove_mean=True)
        stack[i] = centered_fourier_resample(frame, out_height, out_width)
        if progress_every > 0 and ((i + 1) % progress_every == 0 or i + 1 == movie.n_frames):
            log(f"  preprocessed {i + 1}/{movie.n_frames} frames")
    return stack




def build_patch_source_stack_from_raw(
    movie: MovieSource,
    out_height: int,
    out_width: int,
    global_x_output_px: Tensor,
    global_y_output_px: Tensor,
    progress_every: int = 10,
    raw_cache: Optional[Tensor] = None,
) -> Tensor:
    """Build the patch-source stack using unbend.cpp's raw-stack order.

    Original unbend keeps a raw/super-resolution Fourier stack, applies the
    full-frame PhaseShift to that raw stack, resizes it to the output/image_stack
    dimensions, and only then clips patches.  This function mirrors that order
    in a streaming way:

        raw preprocessed frame -> Fourier global shift at raw scale
        -> Fourier resample to output size -> DC removal.

    The returned stack is in real space and output pixels, ready for
    patch_trimming/extract_patch.
    """
    stack = torch.empty(
        (movie.n_frames, out_height, out_width),
        dtype=torch.float32,
        device=movie.device,
    )
    scale_x = movie.width / out_width
    scale_y = movie.height / out_height
    # As in v2, scale in double precision before rounding to float32.
    dx = (global_x_output_px.double() * scale_x).float()
    dy = (global_y_output_px.double() * scale_y).float()
    for i in range(movie.n_frames):
        raw = raw_cache[i] if raw_cache is not None else movie.frame(i, remove_mean=True)
        shifted = phase_shift_stack(raw, dx[i:i+1], dy[i:i+1], batch_size=1)
        if raw_cache is not None:
            raw_cache[i].copy_(shifted)
        out = centered_fourier_resample(shifted, out_height, out_width)
        stack[i] = out - out.mean()
        if progress_every > 0 and ((i + 1) % progress_every == 0 or i + 1 == movie.n_frames):
            log(f"  built patch-source frame {i + 1}/{movie.n_frames}")
    return stack.contiguous()


def rfft_frequency_grids(height: int, width: int, device: torch.device) -> Tuple[Tensor, Tensor]:
    fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)[None, :]
    return fy, fx


def _phase_shift_stack_lowmem(stack: Tensor, shifts_x: Tensor, shifts_y: Tensor) -> Tensor:
    """Shift a small frame batch using the same Fourier phase formula as before."""
    if stack.ndim != 3:
        raise ValueError("_phase_shift_stack_lowmem expects [N,H,W]")
    n, height, width = stack.shape
    shifts_x = shifts_x.to(device=stack.device, dtype=torch.float32).reshape(n)
    shifts_y = shifts_y.to(device=stack.device, dtype=torch.float32).reshape(n)
    fy, fx = rfft_frequency_grids(height, width, stack.device)
    phase_arg = -2.0 * math.pi * (
        shifts_x[:, None, None] * fx[None] + shifts_y[:, None, None] * fy[None]
    )
    phase = torch.polar(torch.ones_like(phase_arg), phase_arg)
    return torch.fft.irfft2(torch.fft.rfft2(stack) * phase, s=(height, width))


def phase_shift_stack(
    stack: Tensor,
    shifts_x: Tensor,
    shifts_y: Tensor,
    batch_size: int = 1,
) -> Tensor:
    """Shift image content by (+x,+y) pixels using the Fourier shift theorem.

    The old implementation formed a full [N,H,W/2+1] phase tensor. This
    version uses the same phase formula, but only for the current batch.
    """
    single = stack.ndim == 2
    if single:
        stack = stack[None]
        shifts_x = shifts_x.reshape(1)
        shifts_y = shifts_y.reshape(1)
    if stack.ndim != 3:
        raise ValueError("phase_shift_stack expects [H,W] or [N,H,W]")
    n = stack.shape[0]
    batch_size = max(1, int(batch_size))
    out = torch.empty_like(stack)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out[start:end] = _phase_shift_stack_lowmem(
            stack[start:end], shifts_x[start:end], shifts_y[start:end]
        )
    return out[0] if single else out


def phase_shift_stack_inplace(
    stack: Tensor,
    shifts_x: Tensor,
    shifts_y: Tensor,
    batch_size: int = 1,
) -> Tensor:
    """In-place batched Fourier shift for independent frames.

    Each frame depends only on itself, so overwriting completed chunks is
    algorithmically identical to creating a second full stack and assigning it.
    """
    if stack.ndim != 3:
        raise ValueError("phase_shift_stack_inplace expects [N,H,W]")
    n = stack.shape[0]
    batch_size = max(1, int(batch_size))
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        shifted = _phase_shift_stack_lowmem(
            stack[start:end], shifts_x[start:end], shifts_y[start:end]
        )
        stack[start:end].copy_(shifted)
        del shifted
    return stack


def bfactor_filter_rfft(height: int, width: int, unitless_bfactor: float, device: torch.device) -> Tensor:
    fy, fx = rfft_frequency_grids(height, width, device)
    radius_sq = fx.square() + fy.square()
    return torch.exp(-0.25 * float(unitless_bfactor) * radius_sq)


def central_cross_mask_rfft(
    height: int,
    width: int,
    vertical_half_width: int,
    horizontal_half_width: int,
    device: torch.device,
) -> Tensor:
    mask = torch.ones((height, width // 2 + 1), dtype=torch.float32, device=device)
    if vertical_half_width > 0:
        mask[:, : vertical_half_width + 1] = 0.0
    if horizontal_half_width > 0:
        rows = torch.arange(height, device=device)
        signed_rows = torch.where(rows <= height // 2, rows, rows - height)
        mask[torch.abs(signed_rows) <= horizontal_half_width, :] = 0.0
    mask[0, 0] = 0.0
    return mask


def correlation_search_indices(
    height: int,
    width: int,
    inner_radius: float,
    outer_radius: float,
    device: torch.device,
) -> Tensor:
    """Flat indices matching the old search mask, without materializing HxW bools."""
    if outer_radius < 0:
        raise ValueError("outer_radius must be non-negative")
    maxr = int(math.ceil(float(outer_radius)))
    min_signed_y = -(height - height // 2 - 1)
    max_signed_y = height // 2
    min_signed_x = -(width - width // 2 - 1)
    max_signed_x = width // 2
    y0, y1 = max(-maxr, min_signed_y), min(maxr, max_signed_y)
    x0, x1 = max(-maxr, min_signed_x), min(maxr, max_signed_x)
    ys = torch.arange(y0, y1 + 1, dtype=torch.int64, device=device)
    xs = torch.arange(x0, x1 + 1, dtype=torch.int64, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    radius_sq = yy.to(torch.float32).square() + xx.to(torch.float32).square()
    keep = radius_sq <= float(outer_radius) ** 2
    if inner_radius > 0:
        keep &= radius_sq >= float(inner_radius) ** 2
    dy = yy[keep]
    dx = xx[keep]
    if dy.numel() == 0:
        raise RuntimeError("Empty correlation search region; check inner/outer shift radii")
    py = torch.where(dy >= 0, dy, dy + height)
    px = torch.where(dx >= 0, dx, dx + width)
    return py * width + px


def estimate_correlation_shifts(
    references: Tensor,
    targets: Tensor,
    unitless_bfactor: float,
    inner_radius: float,
    outer_radius: float,
    mask_central_cross: bool,
    vertical_half_width: int,
    horizontal_half_width: int,
    plans: Optional[dict] = None,
    need_peak: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return shifts to apply to targets so that they align to references."""
    n, height, width = targets.shape
    key = (height, width, targets.device, unitless_bfactor, inner_radius,
           outer_radius, mask_central_cross, vertical_half_width, horizontal_half_width)
    plan = None if plans is None else plans.get(key)
    if plan is None:
        filt = bfactor_filter_rfft(height, width, unitless_bfactor, targets.device)
        mask = (central_cross_mask_rfft(height, width, vertical_half_width,
                                       horizontal_half_width, targets.device)
                if mask_central_cross else None)
        search_index = correlation_search_indices(height, width, inner_radius, outer_radius, targets.device)
        if plans is not None:
            plans[key] = (filt, mask, search_index)
    else:
        filt, mask, search_index = plan
    ref_fft = torch.fft.rfft2(references)
    target_fft = torch.fft.rfft2(targets)
    ref_fft.mul_(filt)
    if mask is not None:
        ref_fft.mul_(mask)
    correlation = torch.fft.irfft2(ref_fft * torch.conj(target_fft), s=(height, width))
    # Gather only legal search pixels instead of allocating a full masked copy.
    search_values = correlation.reshape(n, -1).index_select(1, search_index)
    flat_index = search_index[search_values.argmax(dim=1)]
    py = torch.div(flat_index, width, rounding_mode="floor")
    px = flat_index % width
    batch = torch.arange(n, device=targets.device)

    center = correlation[batch, py, px]

    # Image::FindPeakWithParabolaFit samples a CENTERED correlation image.
    # Our correlation stays in native FFT order. Map only the 3x3 neighborhood
    # to centered physical coordinates, then map valid samples back. In
    # particular, native FFT index 0 is NOT a physical image edge: its left/up
    # neighbors are legitimate. Only the edges of the centered CC image are
    # zero-padded. No movie/reference image is flipped, rotated, or resampled.
    offsets = torch.arange(-1, 2, dtype=torch.long, device=correlation.device)
    centered_x = (px + width // 2) % width
    centered_y = (py + height // 2) % height
    sample_x = centered_x[:, None] + offsets[None, :]
    sample_y = centered_y[:, None] + offsets[None, :]
    valid = (
        (sample_y[:, :, None] >= 0) & (sample_y[:, :, None] < height)
        & (sample_x[:, None, :] >= 0) & (sample_x[:, None, :] < width)
    )
    raw_x = (sample_x - width // 2) % width
    raw_y = (sample_y - height // 2) % height
    square_yx = correlation[batch[:, None, None], raw_y[:, :, None], raw_x[:, None, :]]
    square_yx = torch.where(valid, square_yx, torch.zeros_like(square_yx))
    # Only nine values per frame are promoted, not the full correlation map.
    # C++ indexes scaled_square[x][y], while image arrays are indexed [y,x].
    square = square_yx.to(torch.float64).transpose(1, 2)
    average_of_square = square.mean(dim=(1, 2))
    scale_denominator = torch.where(
        average_of_square != 0.0, average_of_square, torch.ones_like(average_of_square)
    )
    square = square / scale_denominator[:, None, None]
    s00, s01, s02 = square[:, 0, 0], square[:, 0, 1], square[:, 0, 2]
    s10, s11, s12 = square[:, 1, 0], square[:, 1, 1], square[:, 1, 2]
    s20, s21, s22 = square[:, 2, 0], square[:, 2, 1], square[:, 2, 2]

    # Transcription of the original six-coefficient, nine-point formula.
    # Do not replace this with two independent 1-D parabolas or a generic fit.
    c2 = (8.0*s00 - 8.0*s01 + 5.0*s10 - 8.0*s11 + 3.0*s12
          + 2.0*s20 - 8.0*s21 + 6.0*s22) / -6.0
    c3 = (s00 - 2.0*s01 + s02 + s10 - 2.0*s11 + s12
          + s20 - 2.0*s21 + s22) / 6.0
    c4 = (8.0*s00 + 5.0*s01 + 2.0*s02 - 8.0*s10 - 8.0*s11
          - 8.0*s12 + 3.0*s21 + 6.0*s22) / -6.0
    c5 = (s00 - s02 - s20 + s22) / 4.0
    c6 = (s00 + s01 + s02 - 2.0*s10 - 2.0*s11 - 2.0*s12
          + s20 + s21 + s22) / 6.0
    denominator = 4.0*c3*c6 - c5.square()
    degenerate = denominator == 0.0
    safe_denominator = torch.where(degenerate, torch.ones_like(denominator), denominator)
    sub_y = (c4*c5 - 2.0*c2*c6) / safe_denominator - 2.0
    sub_x = (c2*c5 - 2.0*c4*c3) / safe_denominator - 2.0
    # C++ resets only the offending axis to zero; it does NOT clamp to +/-1.
    sub_x = torch.where(degenerate | (sub_x > 1.05) | (sub_x < -1.05), 0.0, sub_x)
    sub_y = torch.where(degenerate | (sub_y > 1.05) | (sub_y < -1.05), 0.0, sub_y)
    sub_x = sub_x.to(torch.float32)
    sub_y = sub_y.to(torch.float32)

    signed_x = torch.where(px <= width // 2, px, px - width).to(torch.float32)
    signed_y = torch.where(py <= height // 2, py, py - height).to(torch.float32)
    if not need_peak:
        return signed_x + sub_x, signed_y + sub_y, center
    c1 = (26.0*s00 - s01 + 2.0*s02 - s10 - 19.0*s11 - 7.0*s12
          + 2.0*s20 - 7.0*s21 + 14.0*s22) / 9.0
    # Match the original fitted peak value and its 15% fallback as well.
    # The alignment callers use only x/y, but the three-result API is retained.
    peak_value = (4.0*c1*c3*c6 - c1*c5.square() - c2.square()*c6
                  + c2*c4*c5 - c4.square()*c3)
    peak_value = peak_value * average_of_square / safe_denominator
    center64 = center.to(torch.float64)
    value_discrepancy = torch.abs((peak_value - center64) / (peak_value + center64))
    peak_value = torch.where(degenerate | (value_discrepancy > 0.15), center64, peak_value)
    peak_value = peak_value.to(center.dtype)
    return signed_x + sub_x, signed_y + sub_y, peak_value

def running_window_bounds(n: int, index: int, window: int) -> Tuple[int, int]:
    if window <= 1:
        return index, index
    window = odd_at_least(window, 3)
    half = (window - 1) // 2
    start = index - half
    end = index + half
    if start < 0:
        end -= start
        start = 0
    if end >= n:
        start -= end - (n - 1)
        end = n - 1
    return max(start, 0), min(end, n - 1)


def running_sum_for_indices(stack: Tensor, window: int, indices: Tensor) -> Tensor:
    """Construct running sums only for requested frames.

    This matches the original cisTEM loop order for each running average and
    avoids a full-stack prefix/cumsum allocation.
    """
    if indices.ndim != 1:
        indices = indices.reshape(-1)
    if window <= 1:
        return stack.index_select(0, indices.to(torch.long))
    n, height, width = stack.shape
    out = torch.empty((indices.numel(), height, width), dtype=stack.dtype, device=stack.device)
    for row, idx in enumerate(indices.to(torch.long).tolist()):
        start, end = running_window_bounds(n, idx, window)
        acc = torch.zeros((height, width), dtype=stack.dtype, device=stack.device)
        for frame in range(start, end + 1):
            acc.add_(stack[frame])
        out[row] = acc
    return out


def running_sum_stack(stack: Tensor, window: int) -> Tensor:
    indices = torch.arange(stack.shape[0], device=stack.device)
    return running_sum_for_indices(stack, window, indices)

def normalize_batch_size(batch_size: int, n_frames: int) -> int:
    return max(1, min(int(batch_size), int(n_frames)))


def running_sum_chunk(stack: Tensor, window: int, start: int, end: int) -> Tensor:
    if window <= 1 or start == end:
        return stack[start:end]  # read-only during correlation
    n = stack.shape[0]
    lo, right = running_window_bounds(n, start, window)
    hi, _ = running_window_bounds(n, end - 1, window)
    # Across frames, not across summands: preserve the float32 addition order.
    sums = stack.new_zeros((hi - lo + 1, *stack.shape[1:]))
    for k in range(right - lo + 1):
        sums.add_(stack[lo + k:hi + k + 1])
    if hi - lo + 1 == end - start:
        return sums
    first = torch.arange(start, end, device=stack.device) - odd_at_least(window, 3) // 2
    return sums.index_select(0, first.clamp_(lo, hi) - lo)


def running_sum_indices(stack: Tensor, window: int, indices: Tensor) -> Tensor:
    return running_sum_for_indices(stack, window, indices.to(torch.long))



def polynomial_smooth(values: Tensor, degree: int = 4) -> Tensor:
    n = values.numel()
    if n <= 2:
        return values.clone()
    degree = min(degree, n - 1)
    t = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=values.device)
    design = torch.stack([t ** p for p in range(degree + 1)], dim=1)
    coeff = torch.linalg.lstsq(design, values.to(torch.float64)[:, None]).solution[:, 0]
    return (design @ coeff).to(values.dtype)


def savitzky_golay_linear(values: Tensor, window: int) -> Tensor:
    """Degree-1 SG with Curve::FitSavitzkyGolayToData's ordered end fits."""
    n = values.numel()
    if window >= n or n < 3:
        return values.clone()
    window = odd_at_least(window, 3)
    if window >= n:
        return values.clone()
    half = window // 2
    out = torch.empty_like(values)
    indices = torch.arange(n, dtype=torch.float64, device=values.device)
    y64 = values.to(torch.float64)

    # All full windows have the same centered design. Solve multi-RHS systems
    # on CUDA, retaining float64 fits and the ordered, rounded end fits.
    x = indices[:window] - float(half)
    design = torch.stack((torch.ones_like(x), x), dim=1)
    if values.is_cuda:
        rhs = y64.unfold(0, window, 1).T.contiguous()
        # Larger RHS counts can select a different cuSOLVER path. Use small
        # blocks to match the scalar fits' rounding on CUDA 12 / PyTorch 2.10.
        for j in range(0, rhs.shape[1], 32):
            block = rhs[:, j:j+32].contiguous()
            out[half+j:half+j+block.size(1)] = torch.linalg.lstsq(design, block).solution[0].to(values.dtype)
    else:
        for i in range(half, n - half):
            coeff = torch.linalg.lstsq(design, y64[i-half:i+half+1, None]).solution[:, 0]
            out[i] = coeff[0].to(values.dtype)

    # Left end: original values outside the fitted interior, already-smoothed
    # values inside it. The right-end condition matters for short curves.
    left_y = y64[:window].clone()
    interior_end = min(window, n - half)
    left_y[half:interior_end] = out[half:interior_end].to(torch.float64)
    coeff = torch.linalg.lstsq(design, left_y[:, None]).solution[:, 0]
    out[:half] = (design[:half] @ coeff).to(values.dtype)

    # Right end: local indices 0..half use the current fitted curve; the last
    # half-window uses raw values. For overlapping end windows, this includes
    # the left end just fitted above, exactly in the original call order.
    end_start = n - window
    right_y = y64[end_start:].clone()
    right_y[: half + 1] = out[end_start : n - half].to(torch.float64)
    coeff = torch.linalg.lstsq(design, right_y[:, None]).solution[:, 0]
    out[n - half :] = (design[half + 1 :] @ coeff).to(values.dtype)
    return out


def robust_outlier_mask(x: Tensor, y: Tensor, smooth_x: Tensor, smooth_y: Tensor) -> Tensor:
    """Original upper-IQR frame test; smooth_x/y are smoothed INCREMENTS.

    SearchOutlierIndices subtracts these increments from cumulative+current
    shifts, not from the current increments alone. Preserve that historical
    residual definition rather than substituting a conventional residual.
    """
    residual = torch.sqrt((x - smooth_x).square() + (y - smooth_y).square())
    return _upper_iqr_outliers(residual)


@dataclass
class AlignmentOptions:
    max_iterations: int
    unitless_bfactor: float
    inner_radius: float
    outer_radius: float
    convergence_threshold: float
    running_average: int
    savitzky_golay_window: int
    use_smoothed_shifts: bool
    mask_central_cross: bool
    vertical_mask_size: int
    horizontal_mask_size: int
    verbose: bool = True
    batch_size: int = 1
    # One options object per alignment pass, shared across its patches. Keep
    # no global GPU tensors between movies. Keys include all filter settings.
    plans: dict = field(default_factory=dict, init=False, repr=False, compare=False)


def _estimate_alignment_shifts_for_indices(
    stack: Tensor,
    reference_sum: Tensor,
    indices: Tensor,
    options: AlignmentOptions,
    unitless_bfactor: Optional[float] = None,
) -> Tuple[Tensor, Tensor]:
    target = running_sum_for_indices(stack, options.running_average, indices)
    references = reference_sum - target
    sx, sy, _ = estimate_correlation_shifts(
        references,
        target,
        options.unitless_bfactor if unitless_bfactor is None else unitless_bfactor,
        options.inner_radius,
        options.outer_radius,
        options.mask_central_cross,
        options.vertical_mask_size,
        options.horizontal_mask_size,
        plans=options.plans, need_peak=False,
    )
    del target, references
    return sx, sy


def iterative_align(
    stack: Tensor,
    options: AlignmentOptions,
    initial_x: Optional[Tensor] = None,
    initial_y: Optional[Tensor] = None,
    *, need_aligned: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    n = stack.shape[0]
    total_x = torch.zeros(n, dtype=torch.float32, device=stack.device) if initial_x is None else initial_x.clone()
    total_y = torch.zeros(n, dtype=torch.float32, device=stack.device) if initial_y is None else initial_y.clone()
    middle = n // 2
    batch_size = normalize_batch_size(options.batch_size, n)

    for iteration in range(1, options.max_iterations + 1):
        reference_sum = stack.sum(dim=0, keepdim=True)
        current_x = torch.empty(n, dtype=torch.float32, device=stack.device)
        current_y = torch.empty(n, dtype=torch.float32, device=stack.device)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            target_chunk = running_sum_chunk(stack, options.running_average, start, end)
            ref_chunk = reference_sum - target_chunk
            sx, sy, _ = estimate_correlation_shifts(
                ref_chunk,
                target_chunk,
                options.unitless_bfactor,
                options.inner_radius,
                options.outer_radius,
                options.mask_central_cross,
                options.vertical_mask_size,
                options.horizontal_mask_size,
                plans=options.plans, need_peak=False,
            )
            current_x[start:end] = sx
            current_y[start:end] = sy
            del target_chunk, ref_chunk, sx, sy

        absolute_x = total_x + current_x
        absolute_y = total_y + current_y
        if options.inner_radius > 0:
            smooth_x = polynomial_smooth(absolute_x, 4)
            smooth_y = polynomial_smooth(absolute_y, 4)
            current_x = smooth_x - total_x
            current_y = smooth_y - total_y
        elif options.use_smoothed_shifts:
            smooth_x = savitzky_golay_linear(absolute_x, options.savitzky_golay_window)
            smooth_y = savitzky_golay_linear(absolute_y, options.savitzky_golay_window)
            current_x = smooth_x - total_x
            current_y = smooth_y - total_y
        else:
            # Smooth_Shifts stores S(total + current) - total. Use the configured
            # window (not a hard-coded 5) and preserve SearchOutlierIndices'
            # cumulative-minus-smoothed-increment residual convention.
            smooth_x = savitzky_golay_linear(absolute_x, options.savitzky_golay_window) - total_x
            smooth_y = savitzky_golay_linear(absolute_y, options.savitzky_golay_window) - total_y
            outliers = robust_outlier_mask(absolute_x, absolute_y, smooth_x, smooth_y)
            if bool(outliers.any()):
                idx = torch.nonzero(outliers, as_tuple=False)[:, 0]
                # B -> 2B: re-estimate only the first outlier set, without
                # applying shifts or changing the reference stack in between.
                for start in range(0, idx.numel(), batch_size):
                    target_idx = idx[start : start + batch_size]
                    rx, ry = _estimate_alignment_shifts_for_indices(
                        stack, reference_sum, target_idx, options,
                        unitless_bfactor=options.unitless_bfactor * 2.0,
                    )
                    current_x[target_idx] = rx
                    current_y[target_idx] = ry
                    del rx, ry

                absolute_x = total_x + current_x
                absolute_y = total_y + current_y
                smooth_x = savitzky_golay_linear(absolute_x, options.savitzky_golay_window) - total_x
                smooth_y = savitzky_golay_linear(absolute_y, options.savitzky_golay_window) - total_y
                new_outliers = robust_outlier_mask(absolute_x, absolute_y, smooth_x, smooth_y)
                idx = torch.nonzero(outliers & new_outliers, as_tuple=False)[:, 0]
                # Restore the original B only for the intersection, not for
                # newly flagged frames. No third smoothing/update is applied.
                for start in range(0, idx.numel(), batch_size):
                    target_idx = idx[start : start + batch_size]
                    rx, ry = _estimate_alignment_shifts_for_indices(
                        stack, reference_sum, target_idx, options,
                        unitless_bfactor=options.unitless_bfactor,
                    )
                    current_x[target_idx] = rx
                    current_y[target_idx] = ry
                    del rx, ry
        del reference_sum

        current_x = current_x - current_x[middle]
        current_y = current_y - current_y[middle]
        magnitude = torch.sqrt(current_x.square() + current_y.square())
        max_shift = float(magnitude.max().item())
        # When only the trajectory is consumed, the last image update is dead.
        if need_aligned or (iteration < options.max_iterations and not (max_shift <= options.convergence_threshold)):
            phase_shift_stack_inplace(stack, current_x, current_y, batch_size=batch_size)
        total_x += current_x
        total_y += current_y

        if options.verbose:
            log(f"    iteration {iteration:2d}: max incremental shift = {max_shift:.4f} px")
        if max_shift <= options.convergence_threshold:
            break
    return stack, total_x, total_y


def choose_prebin(output_pixel_size: float) -> int:
    return max(1, round_nearest(5.0 / output_pixel_size))


def global_align(
    output_stack: Tensor,
    output_pixel_size: float,
    minimum_shift_angstrom: float,
    maximum_shift_angstrom: float,
    termination_angstrom: float,
    bfactor_angstrom_sq: float,
    max_iterations: int,
    running_average: int,
    sg_window: int,
    smooth_global: bool,
    mask_central_cross: bool,
    vertical_mask_size: int,
    horizontal_mask_size: int,
    batch_size: int = 1,
    *, need_aligned: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    n, out_h, out_w = output_stack.shape
    batch_size = normalize_batch_size(batch_size, n)
    prebin = choose_prebin(output_pixel_size)
    pre_h = max(16, round_nearest(out_h / prebin))
    pre_w = max(16, round_nearest(out_w / prebin))
    actual_prebin = 0.5 * (out_h / pre_h + out_w / pre_w)
    align_pixel = output_pixel_size * actual_prebin
    log(
        f"Global alignment: output {out_w}x{out_h}, pre-alignment {pre_w}x{pre_h}, "
        f"alignment pixel {align_pixel:.4f} A"
    )
    same_scale_alignment = (pre_h, pre_w) == (out_h, out_w)
    if same_scale_alignment:
        # Align output_stack itself in-place.  The unaligned output stack is not
        # used again, so this avoids a second full-size aligned copy.
        working = output_stack
    else:
        working = centered_fourier_resample_stack_chunked(
            output_stack, pre_h, pre_w, batch_size=batch_size
        )
    minimum_px = max(1.01, minimum_shift_angstrom / align_pixel)
    maximum_px = maximum_shift_angstrom / align_pixel
    termination_px = max(1.0 if actual_prebin > 1.0 else 0.0, termination_angstrom / align_pixel)
    unitless_b = bfactor_angstrom_sq / (align_pixel * align_pixel)

    initial = AlignmentOptions(
        max_iterations=1,
        unitless_bfactor=unitless_b,
        inner_radius=minimum_px,
        outer_radius=maximum_px,
        convergence_threshold=termination_px,
        running_average=running_average,
        savitzky_golay_window=sg_window,
        use_smoothed_shifts=True,
        mask_central_cross=mask_central_cross,
        vertical_mask_size=vertical_mask_size,
        horizontal_mask_size=horizontal_mask_size,
        batch_size=batch_size,
    )
    log("  initial full-frame search")
    working, sx, sy = iterative_align(working, initial)

    main = AlignmentOptions(
        max_iterations=max_iterations,
        unitless_bfactor=unitless_b,
        inner_radius=0.0,
        outer_radius=maximum_px,
        convergence_threshold=termination_px,
        running_average=running_average,
        savitzky_golay_window=sg_window,
        use_smoothed_shifts=smooth_global,
        mask_central_cross=mask_central_cross,
        vertical_mask_size=vertical_mask_size,
        horizontal_mask_size=horizontal_mask_size,
        batch_size=batch_size,
    )
    log("  main full-frame refinement")
    working, sx, sy = iterative_align(working, main, sx, sy, need_aligned=same_scale_alignment and need_aligned)

    scale_x = out_w / pre_w
    scale_y = out_h / pre_h
    sx_out = sx * scale_x
    sy_out = sy * scale_y

    if same_scale_alignment:
        aligned_output = working
    else:
        del working
        release_memory(output_stack.device)
        aligned_output = phase_shift_stack_inplace(
            output_stack, sx_out, sy_out, batch_size=batch_size
        )

    if actual_prebin > 1.0001:
        final_opts = AlignmentOptions(
            max_iterations=max_iterations,
            unitless_bfactor=bfactor_angstrom_sq / (output_pixel_size * output_pixel_size),
            inner_radius=0.0,
            outer_radius=maximum_shift_angstrom / output_pixel_size,
            convergence_threshold=1.0,
            running_average=running_average,
            savitzky_golay_window=5,
            use_smoothed_shifts=smooth_global,
            mask_central_cross=mask_central_cross,
            vertical_mask_size=vertical_mask_size,
            horizontal_mask_size=horizontal_mask_size,
            batch_size=batch_size,
        )
        log("  final output-scale refinement")
        aligned_output, sx_out, sy_out = iterative_align(
            aligned_output, final_opts, sx_out, sy_out, need_aligned=need_aligned
        )
    return aligned_output, sx_out, sy_out


def auto_patch_geometry(
    height: int,
    width: int,
    output_pixel_size: float,
    model: str,
    requested_x: int,
    requested_y: int,
    requested_size: int,
) -> Tuple[int, int, int, np.ndarray]:
    """Reproduce the patch geometry constructed in unbend.cpp."""
    if requested_size > 0:
        patch_size = int(requested_size)
    elif output_pixel_size < 0.5:
        patch_size = 1024
    elif output_pixel_size > 2.0:
        patch_size = max(16, int(512.0 / output_pixel_size))
        if patch_size % 16:
            patch_size = 16 * (patch_size // 16 + 1)
    else:
        patch_size = 512

    if requested_x > 0 and requested_y > 0:
        nx, ny = int(requested_x), int(requested_y)
        patch_size = max(patch_size, width // nx, height // ny)
        if model == "spline" and (nx < 4 or ny < 4):
            raise ValueError("Spline distortion requires at least 4 x 4 patches")
    else:
        nx = int(math.ceil(width / float(patch_size)))
        ny = int(math.ceil(height / float(patch_size)))
        nx = max(2, nx)
        ny = max(2, ny)
        if model == "spline":
            nx = max(4, nx)
            ny = max(4, ny)

    step_x = round_nearest(width / float(nx) / 2.0)
    step_y = round_nearest(height / float(ny) / 2.0)
    x_centers = np.array([i * step_x * 2 + step_x for i in range(nx)], dtype=np.float64)
    y_centers = np.empty(ny, dtype=np.float64)
    for i in range(ny):
        y_centers[ny - i - 1] = height - i * step_y * 2 - step_y
    centers = np.array([(x, y) for y in y_centers for x in x_centers], dtype=np.float64)
    return nx, ny, int(patch_size), centers


def extract_patch(
    stack: Tensor,
    center_x: float,
    center_y: float,
    size: int,
    mean_padding: bool,
    frame_means: Optional[Tensor] = None,
) -> Tensor:
    """Clip a square patch, using per-frame mean padding as in cisTEM ClipInto."""
    if stack.ndim != 3:
        raise ValueError("extract_patch expects [frames,height,width]")
    n, height, width = stack.shape
    # cisTEM receives an integer center offset relative to the image center.
    center_ix = round_nearest(center_x)
    center_iy = round_nearest(center_y)
    x0 = center_ix - size // 2
    y0 = center_iy - size // 2
    x1 = x0 + size
    y1 = y0 + size
    x0c, x1c = max(0, x0), min(width, x1)
    y0c, y1c = max(0, y0), min(height, y1)

    if (x0, y0, x1, y1) == (x0c, y0c, x1c, y1c):
        return stack[:, y0:y1, x0:x1].clone(memory_format=torch.contiguous_format)
    if mean_padding:
        fill = frame_means if frame_means is not None else stack.mean(dim=(-2, -1), keepdim=True)
        patch = fill.expand(n, size, size).clone()
    else:
        patch = torch.zeros((n, size, size), dtype=stack.dtype, device=stack.device)
    ox0 = x0c - x0
    oy0 = y0c - y0
    patch[:, oy0 : oy0 + (y1c - y0c), ox0 : ox0 + (x1c - x0c)] = stack[:, y0c:y1c, x0c:x1c]
    return patch.contiguous()


def align_patches(
    stack: Tensor,
    centers: np.ndarray,
    patch_size: int,
    pixel_size: float,
    bfactor_angstrom_sq: float,
    maximum_shift_angstrom: float,
    termination_angstrom: float,
    max_iterations: int,
    running_average: int,
    mask_central_cross: bool,
    vertical_mask_size: int,
    horizontal_mask_size: int,
    batch_size: int = 1,
) -> Tuple[Tensor, Tensor]:
    n_frames = stack.shape[0]
    n_patches = centers.shape[0]
    all_x = torch.empty((n_frames, n_patches), dtype=torch.float32, device=stack.device)
    all_y = torch.empty_like(all_x)
    options = AlignmentOptions(
        max_iterations=max_iterations,
        unitless_bfactor=bfactor_angstrom_sq / (pixel_size * pixel_size),
        inner_radius=0.0,
        outer_radius=maximum_shift_angstrom / pixel_size,
        convergence_threshold=termination_angstrom / pixel_size,
        running_average=running_average,
        savitzky_golay_window=3,
        use_smoothed_shifts=True,
        mask_central_cross=mask_central_cross,
        vertical_mask_size=vertical_mask_size,
        horizontal_mask_size=horizontal_mask_size,
        verbose=False,
        batch_size=96,
    )

    frame_means = stack.mean(dim=(-2, -1), keepdim=True)
    for p, (cx, cy) in enumerate(centers):
        patch = extract_patch(stack, float(cx), float(cy), patch_size, mean_padding=True, frame_means=frame_means)
        patch.sub_(patch.mean(dim=(-2, -1), keepdim=True))
        _, sx, sy = iterative_align(patch, options, need_aligned=False)
        all_x[:, p] = sx
        all_y[:, p] = sy
        if (p + 1) % max(1, min(24, n_patches)) == 0 or p + 1 == n_patches:
            log(f"  aligned patches {p + 1}/{n_patches}")
    return all_x, all_y


def _upper_iqr_outliers(values: Tensor) -> Tensor:
    values64 = values.to(torch.float64)
    q1 = torch.quantile(values64, 0.25, interpolation="linear")
    q3 = torch.quantile(values64, 0.75, interpolation="linear")
    return values64 > q3 + 1.5 * (q3 - q1)


def detect_bad_patch_trajectories(shifts_x: Tensor, shifts_y: Tensor) -> Tensor:
    """Port of utilities.h FixOutliers trajectory-level IQR test."""
    if shifts_x.shape[0] < 2:
        return torch.zeros(shifts_x.shape[1], dtype=torch.bool, device=shifts_x.device)
    std_x = torch.diff(shifts_x.to(torch.float64), dim=0).std(dim=0, unbiased=False)
    std_y = torch.diff(shifts_y.to(torch.float64), dim=0).std(dim=0, unbiased=False)
    return (_upper_iqr_outliers(std_x) | _upper_iqr_outliers(std_y)).to(shifts_x.device)


def replace_bad_patch_trajectories(
    shifts_x: Tensor,
    shifts_y: Tensor,
    centers: np.ndarray,
    bad: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Replace each bad patch by the nearest good patch, matching FixOutliers."""
    if not bool(bad.any()):
        return shifts_x, shifts_y
    good_idx = torch.nonzero(~bad, as_tuple=False).flatten()
    bad_idx = torch.nonzero(bad, as_tuple=False).flatten()
    if good_idx.numel() == 0:
        log("WARNING: every patch was classified as an outlier; no replacement applied")
        return shifts_x, shifts_y
    center_t = torch.as_tensor(centers, dtype=torch.float64, device=shifts_x.device)
    dist = torch.cdist(center_t[bad_idx], center_t[good_idx])
    nearest = good_idx[dist.argmin(dim=1)]
    fixed_x = shifts_x.clone()
    fixed_y = shifts_y.clone()
    fixed_x[:, bad_idx] = shifts_x[:, nearest]
    fixed_y[:, bad_idx] = shifts_y[:, nearest]
    return fixed_x, fixed_y


def ordinary_lstsq(design: Tensor, values: Tensor) -> Tensor:
    """Unregularized least squares with column scaling for numerical stability."""
    a = design.to(torch.float64)
    b = values.to(torch.float64)
    scales = torch.linalg.vector_norm(a, dim=0).clamp_min(1.0e-15)
    scaled = a / scales
    solution = torch.linalg.lstsq(scaled, b).solution / scales
    return solution.to(torch.float32)


class MotionModel:
    def evaluate_points(self, x: Tensor, y: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError

    def evaluate_grid(
        self,
        height: int,
        width: int,
        frame_index: int,
        coordinate_scale_x: float = 1.0,
        coordinate_scale_y: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError


@dataclass
class PolynomialMotionModel(MotionModel):
    model_type: str
    coeff_x: Tensor
    coeff_y: Tensor

    def design(self, x: Tensor, y: Tensor, t: Tensor) -> Tensor:
        x = x.to(torch.float64)
        y = y.to(torch.float64)
        t = t.to(torch.float64)
        t1, t2, t3 = t, t.square(), t.pow(3)
        if self.model_type == "linear":
            return torch.stack(
                (t1, t2, t3, x * t1, x * t2, x * t3, y * t1, y * t2, y * t3),
                dim=-1,
            )
        return torch.stack(
            (
                t1, t2, t3,
                x * t1, x * t2, x * t3,
                x.square() * t1, x.square() * t2, x.square() * t3,
                y * t1, y * t2, y * t3,
                y.square() * t1, y.square() * t2, y.square() * t3,
                x * y * t1, x * y * t2, x * y * t3,
            ),
            dim=-1,
        )

    def evaluate_points(self, x: Tensor, y: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        d = self.design(x, y, t)
        cx = self.coeff_x.to(device=d.device, dtype=d.dtype)
        cy = self.coeff_y.to(device=d.device, dtype=d.dtype)
        return (d @ cx).to(torch.float32), (d @ cy).to(torch.float32)

    def evaluate_grid(
        self,
        height: int,
        width: int,
        frame_index: int,
        coordinate_scale_x: float = 1.0,
        coordinate_scale_y: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor]:
        device = device or self.coeff_x.device
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=device) / coordinate_scale_y,
            torch.arange(width, dtype=torch.float32, device=device) / coordinate_scale_x,
            indexing="ij",
        )
        t = float(frame_index)
        t2 = t * t
        t3 = t2 * t

        def evaluate(coeff: Tensor) -> Tensor:
            c = coeff.to(device=device, dtype=torch.float32)
            base = c[0] * t + c[1] * t2 + c[2] * t3
            xterm = c[3] * t + c[4] * t2 + c[5] * t3
            if self.model_type == "linear":
                yterm = c[6] * t + c[7] * t2 + c[8] * t3
                return base + xx * xterm + yy * yterm
            x2term = c[6] * t + c[7] * t2 + c[8] * t3
            yterm = c[9] * t + c[10] * t2 + c[11] * t3
            y2term = c[12] * t + c[13] * t2 + c[14] * t3
            xyterm = c[15] * t + c[16] * t2 + c[17] * t3
            return base + xx * xterm + xx.square() * x2term + yy * yterm + yy.square() * y2term + xx * yy * xyterm

        return evaluate(self.coeff_x), evaluate(self.coeff_y)


def _cubic_weights(frac: Tensor) -> Tensor:
    f2 = frac.square()
    f3 = f2 * frac
    return torch.stack(
        (
            (1.0 - frac).pow(3) / 6.0,
            (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
            (-3.0 * f3 + 3.0 * f2 + 3.0 * frac + 1.0) / 6.0,
            f3 / 6.0,
        ),
        dim=-1,
    )


def _extended_cubic_basis(coords: Tensor, n_internal: int, spacing: float) -> Tensor:
    """Basis on the n+2 explicit ghost coefficients used by the C++ splines."""
    if n_internal < 2:
        raise ValueError("At least two internal spline controls are required")
    if spacing <= 0:
        raise ValueError("Spline knot spacing must be positive")
    dtype = coords.dtype if coords.dtype in (torch.float32, torch.float64) else torch.float32
    u = coords.to(dtype) / float(spacing)
    u = u.clamp(0.0, float(n_internal - 1))
    cell = torch.floor(u).to(torch.long)
    endpoint = cell >= n_internal - 1
    cell = torch.where(endpoint, torch.full_like(cell, n_internal - 2), cell)
    frac = torch.where(endpoint, torch.ones_like(u), u - cell.to(u.dtype))
    weights = _cubic_weights(frac)
    indices = cell[:, None] + torch.arange(4, device=coords.device)[None, :]
    basis = torch.zeros((coords.numel(), n_internal + 2), dtype=dtype, device=coords.device)
    basis.scatter_add_(1, indices, weights)
    return basis


def _one_dimensional_ghost_map(n_internal: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    mapping = torch.zeros((n_internal + 2, n_internal), dtype=dtype, device=device)
    mapping[0, 0] = 2.0
    mapping[0, 1] = -1.0
    mapping[1 : n_internal + 1] = torch.eye(n_internal, dtype=dtype, device=device)
    mapping[-1, -1] = 2.0
    mapping[-1, -2] = -1.0
    return mapping


def _internal_cubic_basis(coords: Tensor, n_internal: int, spacing: float) -> Tensor:
    basis = _extended_cubic_basis(coords, n_internal, spacing)
    return basis @ _one_dimensional_ghost_map(n_internal, coords.device, basis.dtype)


def _spatial_ghost_map(ny: int, nx: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Exact UpdateSpline2dControlPoints linear map, including diagonal corners."""
    out = torch.zeros(((ny + 2) * (nx + 2), ny * nx), dtype=dtype, device=device)

    def go(i: int, j: int) -> int:
        return i * (nx + 2) + j

    def ii(i: int, j: int) -> int:
        return i * nx + j

    for i in range(ny):
        for j in range(nx):
            out[go(i + 1, j + 1), ii(i, j)] = 1.0
    for i in range(ny):
        out[go(i + 1, 0), ii(i, 0)] = 2.0
        out[go(i + 1, 0), ii(i, 1)] = -1.0
        out[go(i + 1, nx + 1), ii(i, nx - 1)] = 2.0
        out[go(i + 1, nx + 1), ii(i, nx - 2)] = -1.0
    for j in range(nx):
        out[go(0, j + 1), ii(0, j)] = 2.0
        out[go(0, j + 1), ii(1, j)] = -1.0
        out[go(ny + 1, j + 1), ii(ny - 1, j)] = 2.0
        out[go(ny + 1, j + 1), ii(ny - 2, j)] = -1.0
    out[go(0, 0), ii(0, 0)] = 2.0
    out[go(0, 0), ii(1, 1)] = -1.0
    out[go(ny + 1, nx + 1), ii(ny - 1, nx - 1)] = 2.0
    out[go(ny + 1, nx + 1), ii(ny - 2, nx - 2)] = -1.0
    out[go(0, nx + 1), ii(0, nx - 1)] = 2.0
    out[go(0, nx + 1), ii(1, nx - 2)] = -1.0
    out[go(ny + 1, 0), ii(ny - 1, 0)] = 2.0
    out[go(ny + 1, 0), ii(ny - 2, 1)] = -1.0
    return out


def _spatial_internal_basis(
    x: Tensor,
    y: Tensor,
    nx: int,
    ny: int,
    knot_dx: float,
    knot_dy: float,
    ghost_map: Optional[Tensor] = None,
) -> Tensor:
    bx = _extended_cubic_basis(x, nx, knot_dx)
    by = _extended_cubic_basis(y, ny, knot_dy)
    ghost_basis = torch.einsum("ni,nj->nij", by, bx).reshape(x.numel(), -1)
    if ghost_map is None:
        ghost_map = _spatial_ghost_map(ny, nx, x.device, ghost_basis.dtype)
    return ghost_basis @ ghost_map


def _extend_spatial_controls(control: Tensor) -> Tensor:
    """Apply bicubicspline::UpdateSpline2dControlPoints to [ny,nx]."""
    ny, nx = control.shape
    q = torch.empty((ny + 2, nx + 2), dtype=control.dtype, device=control.device)
    q[1:-1, 1:-1] = control
    q[1:-1, 0] = 2.0 * control[:, 0] - control[:, 1]
    q[1:-1, -1] = 2.0 * control[:, -1] - control[:, -2]
    q[0, 1:-1] = 2.0 * control[0] - control[1]
    q[-1, 1:-1] = 2.0 * control[-1] - control[-2]
    q[0, 0] = 2.0 * control[0, 0] - control[1, 1]
    q[-1, -1] = 2.0 * control[-1, -1] - control[-2, -2]
    q[0, -1] = 2.0 * control[0, -1] - control[1, -2]
    q[-1, 0] = 2.0 * control[-1, 0] - control[-2, 1]
    return q


@dataclass
class SplineMotionModel(MotionModel):
    control_x: Tensor
    control_y: Tensor
    knot_dx: float
    knot_dy: float
    knot_dose: float
    exposure_per_frame: float
    width: float
    height: float
    n_frames: int

    @property
    def nz(self) -> int:
        return int(self.control_x.shape[0])

    @property
    def ny(self) -> int:
        return int(self.control_x.shape[1])

    @property
    def nx(self) -> int:
        return int(self.control_x.shape[2])

    def _time_coordinates(self, frame_index: Tensor) -> Tensor:
        dtype = frame_index.dtype if frame_index.dtype in (torch.float32, torch.float64) else torch.float32
        return (frame_index.to(dtype) + 1.0) * float(self.exposure_per_frame)

    def design_matrix(
        self, x: Tensor, y: Tensor, t: Tensor,
        *, temporal_basis: Optional[Tensor] = None, ghost_map: Optional[Tensor] = None,
    ) -> Tensor:
        bt = temporal_basis
        if bt is None:
            bt = _internal_cubic_basis(self._time_coordinates(t), self.nz, self.knot_dose)
        bs = _spatial_internal_basis(x.to(torch.float64), y.to(torch.float64),
                                     self.nx, self.ny, self.knot_dx, self.knot_dy, ghost_map)
        return torch.einsum("nz,np->nzp", bt, bs).reshape(x.numel(), -1)

    def evaluate_points(self, x: Tensor, y: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        return self._evaluate_design(self.design_matrix(x, y, t))

    def _evaluate_design(self, design: Tensor) -> Tuple[Tensor, Tensor]:
        cx = self.control_x.reshape(-1).to(device=design.device, dtype=design.dtype)
        cy = self.control_y.reshape(-1).to(device=design.device, dtype=design.dtype)
        return (design @ cx).to(torch.float32), (design @ cy).to(torch.float32)

    def evaluate_grid(
        self,
        height: int,
        width: int,
        frame_index: int,
        coordinate_scale_x: float = 1.0,
        coordinate_scale_y: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor]:
        device = device or self.control_x.device
        time = torch.tensor([float(frame_index)], dtype=torch.float32, device=device)
        bt = _internal_cubic_basis(self._time_coordinates(time), self.nz, self.knot_dose)[0]
        cx = self.control_x.to(device=device, dtype=torch.float32)
        cy = self.control_y.to(device=device, dtype=torch.float32)
        internal_x = torch.einsum("z,zyx->yx", bt, cx)
        internal_y = torch.einsum("z,zyx->yx", bt, cy)
        qx = _extend_spatial_controls(internal_x)
        qy = _extend_spatial_controls(internal_y)
        xcoords = torch.arange(width, dtype=torch.float32, device=device) / coordinate_scale_x
        ycoords = torch.arange(height, dtype=torch.float32, device=device) / coordinate_scale_y
        bx = _extended_cubic_basis(xcoords, self.nx, self.knot_dx)
        by = _extended_cubic_basis(ycoords, self.ny, self.knot_dy)
        field_x = by @ qx @ bx.T
        field_y = by @ qy @ bx.T
        return field_x, field_y


@dataclass
class SumMotionModel(MotionModel):
    first: MotionModel
    second: MotionModel

    def evaluate_points(self, x: Tensor, y: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        ax, ay = self.first.evaluate_points(x, y, t)
        bx, by = self.second.evaluate_points(x, y, t)
        return ax + bx, ay + by

    def evaluate_grid(
        self,
        height: int,
        width: int,
        frame_index: int,
        coordinate_scale_x: float = 1.0,
        coordinate_scale_y: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor]:
        ax, ay = self.first.evaluate_grid(height, width, frame_index, coordinate_scale_x, coordinate_scale_y, device)
        bx, by = self.second.evaluate_grid(height, width, frame_index, coordinate_scale_x, coordinate_scale_y, device)
        return ax + bx, ay + by


def fit_polynomial_motion(
    model_type: str,
    centers: np.ndarray,
    shifts_x: Tensor,
    shifts_y: Tensor,
    bad_patches: Tensor,
) -> PolynomialMotionModel:
    n_frames, n_patches = shifts_x.shape
    keep = ~bad_patches
    if not bool(keep.any()):
        keep = torch.ones_like(keep)
    cx = torch.as_tensor(centers[:, 0], dtype=torch.float64, device=shifts_x.device)[keep]
    cy = torch.as_tensor(centers[:, 1], dtype=torch.float64, device=shifts_x.device)[keep]
    x = cx[None].expand(n_frames, -1).reshape(-1)
    y = cy[None].expand(n_frames, -1).reshape(-1)
    t = torch.arange(n_frames, dtype=torch.float64, device=shifts_x.device)[:, None].expand(n_frames, cx.numel()).reshape(-1)
    model = PolynomialMotionModel(model_type, torch.empty(0, device=shifts_x.device), torch.empty(0, device=shifts_x.device))
    design = model.design(x, y, t)
    model.coeff_x = ordinary_lstsq(design, shifts_x[:, keep].reshape(-1))
    model.coeff_y = ordinary_lstsq(design, shifts_y[:, keep].reshape(-1))
    return model


def choose_spline_geometry(
    nx_patches: int,
    ny_patches: int,
    n_frames: int,
    exposure_per_frame: float,
    width: int,
    height: int,
) -> Tuple[int, int, int, float, float, float, float]:
    nx = nx_patches if nx_patches < 6 else round_nearest(nx_patches * 2.0 / 3.0)
    ny = ny_patches if ny_patches < 6 else round_nearest(ny_patches * 2.0 / 3.0)
    nx = max(2, nx)
    ny = max(2, ny)
    effective_exposure = float(exposure_per_frame)
    if effective_exposure <= 0:
        effective_exposure = 1.0
        log("WARNING: spline time coordinate uses 1.0 frame-unit because exposure/frame is zero")
    total_dose = effective_exposure * n_frames
    sample_dose = 4.0 if total_dose >= 12.0 else total_dose / 4.0
    sample_dose = max(sample_dose, effective_exposure * 1.0e-6)
    nz = int(math.ceil(total_dose / sample_dose) + 1)
    if nz > n_frames:
        nz = n_frames
        sample_dose = total_dose / max(nz - 1, 1)  # fix the stale-knot-spacing bug in C++
    nz = max(2, nz)
    knot_dx = float(math.ceil(width / float(nx - 1)))
    knot_dy = float(math.ceil(height / float(ny - 1)))
    return nx, ny, nz, knot_dx, knot_dy, float(sample_dose), effective_exposure


def fit_spline_motion(
    centers: np.ndarray,
    shifts_x: Tensor,
    shifts_y: Tensor,
    width: int,
    height: int,
    nx_control: int,
    ny_control: int,
    nz_control: int,
    knot_dx: float,
    knot_dy: float,
    knot_dose: float,
    exposure_per_frame: float,
) -> SplineMotionModel:
    n_frames, n_patches = shifts_x.shape
    cx = torch.as_tensor(centers[:, 0], dtype=torch.float64, device=shifts_x.device)
    cy = torch.as_tensor(centers[:, 1], dtype=torch.float64, device=shifts_x.device)
    x = cx[None].expand(n_frames, n_patches).reshape(-1)
    y = cy[None].expand(n_frames, n_patches).reshape(-1)
    t = torch.arange(n_frames, dtype=torch.float64, device=shifts_x.device)[:, None].expand(n_frames, n_patches).reshape(-1)
    prototype = SplineMotionModel(
        torch.zeros((nz_control, ny_control, nx_control), device=shifts_x.device),
        torch.zeros((nz_control, ny_control, nx_control), device=shifts_x.device),
        knot_dx, knot_dy, knot_dose, exposure_per_frame, float(width), float(height), n_frames,
    )
    design = prototype.design_matrix(x, y, t)
    coeff_x = ordinary_lstsq(design, shifts_x.reshape(-1))
    coeff_y = ordinary_lstsq(design, shifts_y.reshape(-1))
    prototype.control_x = coeff_x.reshape(nz_control, ny_control, nx_control)
    prototype.control_y = coeff_y.reshape(nz_control, ny_control, nx_control)
    return prototype


def _build_cc_phi(m: int, n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    total = (m + 2) * (n + 2)
    target_device, device = device, torch.device("cpu")
    phi = torch.zeros((total, total), dtype=dtype, device=device)
    # Build the nine nonzero diagonals on the host in nine assignments.
    row = torch.arange(n*m)
    base = row + 2 * (row // n)
    for dj, wy in enumerate((1.0, 4.0, 1.0)):
        for di, wx in enumerate((1.0, 4.0, 1.0)):
            phi[row, base + di + dj*(n+2)] = wy*wx
    # The original loops are square-map specific; CC maps are fixed square maps.
    for i in range(m):
        row = n * m + i
        base = (i + 1) * (n + 2)
        phi[row, base : base + 3] = torch.tensor((1.0, -2.0, 1.0), dtype=dtype, device=device)
    for i in range(m):
        row = n * m + m + i
        base = (i + 1) * (n + 2) + n - 1
        phi[row, base : base + 3] = torch.tensor((1.0, -2.0, 1.0), dtype=dtype, device=device)
    for i in range(n):
        row = n * m + 2 * m + i
        phi[row, 1 + i] = 1.0
        phi[row, 1 + i + n + 2] = -2.0
        phi[row, 1 + i + 2 * (n + 2)] = 1.0
    for i in range(n):
        row = n * m + 2 * m + n + i
        phi[row, total - 1 - (1 + i)] = 1.0
        phi[row, total - 1 - (1 + i + n + 2)] = -2.0
        phi[row, total - 1 - (1 + i + 2 * (n + 2))] = 1.0
    r = n * m + 2 * m + 2 * n
    phi[r, 0] = 1.0; phi[r, n + 3] = -2.0; phi[r, 2 * (n + 2) + 2] = 1.0
    phi[r + 1, n + 1] = 1.0; phi[r + 1, 2 * (n + 2) - 2] = -2.0; phi[r + 1, 3 * (n + 2) - 3] = 1.0
    phi[r + 2, total - (n + 2)] = 1.0; phi[r + 2, total - 2 * (n + 2) + 1] = -2.0; phi[r + 2, total - 3 * (n + 2) + 2] = 1.0
    phi[r + 3, total - 2 * (n + 2) - 3] = 1.0; phi[r + 3, total - (n + 2) - 2] = -2.0; phi[r + 3, total - 1] = 1.0
    return phi.to(target_device)


def cc_maps_to_bicubic_coefficients(cc_maps: Tensor) -> Tensor:
    """Port bicubicspline::CalcPhi/CalcQz for a batch of square CC maps.

    The C++ code uses double-precision dlib matrices.  The maps are only
    32 x 32 in the unbend R1 path, so using float64 here is inexpensive and
    avoids small coefficient differences in the continuous CC objective.
    """
    count, m, n = cc_maps.shape
    if m != n:
        raise ValueError("The supplied bicubicspline implementation assumes square CC maps")
    solve_dtype = torch.float64
    log(f"  converting {count} CC maps to bicubic coefficients")
    t0 = time.perf_counter()
    phi = _build_cc_phi(m, n, cc_maps.device, solve_dtype)
    total = (m + 2) * (n + 2)
    rhs = torch.zeros((total, count), dtype=solve_dtype, device=cc_maps.device)
    # Generate_CoeffSpline stores tmpimg.real_values in row-major order:
    # z_on_knot(ii * dim + jj) = tmpimg(ii, jj).
    rhs[: m * n] = cc_maps.to(solve_dtype).reshape(count, m * n).T
    coeff = torch.linalg.solve(phi, rhs * 36.0)
    log(f"    solved CC coefficients in {time.perf_counter()-t0:.2f} s")
    return coeff.T.reshape(count, m + 2, n + 2).contiguous()

def sample_cc_bicubic(coeff: Tensor, x: Tensor, y: Tensor) -> Tensor:
    count, my, nx = coeff.shape
    m, n = my - 2, nx - 2
    ux = x.to(coeff.dtype).clamp(0.0, float(n - 1))
    uy = y.to(coeff.dtype).clamp(0.0, float(m - 1))
    pv = torch.floor(ux).to(torch.long)
    pu = torch.floor(uy).to(torch.long)
    end_x = pv >= n - 1
    end_y = pu >= m - 1
    pv = torch.where(end_x, torch.full_like(pv, n - 2), pv)
    pu = torch.where(end_y, torch.full_like(pu, m - 2), pu)
    vx = torch.where(end_x, torch.ones_like(ux), ux - pv.to(ux.dtype))
    vy = torch.where(end_y, torch.ones_like(uy), uy - pu.to(uy.dtype))
    wx = _cubic_weights(vx)
    wy = _cubic_weights(vy)
    ar = torch.arange(4, device=coeff.device)
    rows = pu[:, None] + ar[None]
    cols = pv[:, None] + ar[None]
    batch = torch.arange(count, device=coeff.device)
    values = coeff[batch[:, None, None], rows[:, :, None], cols[:, None, :]]
    return torch.einsum("ni,nij,nj->n", wy, values, wx)


def generate_residual_cc_coefficients(
    aligned_stack: Tensor,
    centers: np.ndarray,
    patch_size: int,
    initial_model: SplineMotionModel,
    unitless_bfactor: float,
    cc_size: int = 32,
    batch_size: int = 1,
) -> Tensor:
    """Generate unbend R1 CC-map splines from the R0-shifted patch_pix stack.

    This mirrors the C++ spline path:
      patch_trimming_basedon_locations(..., mean_padding=false, "patch_pix")
      Spline_Shift_Implement(patch_stack)       # apply R0 to each patch/frame
      Generate_CoeffSpline(ccmap_stack, patch_stack, coeffspline_unitless_bfactor)

    Output order is patch-major, i.e. patch * n_frames + frame, matching
    ccmap_stack.spline_stack[patch_ind * image_no + img_ind] in the loss.
    """
    if cc_size % 2 or cc_size < 4:
        raise ValueError("CC map size must be an even integer >= 4")
    n_frames = aligned_stack.shape[0]
    frame_idx = torch.arange(n_frames, dtype=torch.float32, device=aligned_stack.device)
    # Keep the original per-patch GEMV shape. Combining all patches into
    # one GEMV can change the float32 shifts on short or small movies.
    bt = _internal_cubic_basis(initial_model._time_coordinates(frame_idx),
                               initial_model.nz, initial_model.knot_dose)
    ghost = _spatial_ghost_map(initial_model.ny, initial_model.nx, aligned_stack.device, torch.float64)
    cc_patch_major = []
    filt = bfactor_filter_rfft(patch_size, patch_size, unitless_bfactor, aligned_stack.device)
    if patch_size < cc_size:
        raise ValueError("R1 refinement requires a patch at least as large as the CC map")
    center = torch.arange(-cc_size // 2, cc_size // 2, device=aligned_stack.device) % patch_size
    for p, (cx, cy) in enumerate(centers):
        # patch_pix uses zero padding, not mean padding.  In C++ the cropped
        # patch is FFT'd and ZeroCentralPixel() is called before R0 PhaseShift.
        patch = extract_patch(aligned_stack, float(cx), float(cy), patch_size, mean_padding=False)
        patch.sub_(patch.mean(dim=(-2, -1), keepdim=True))

        px = torch.full_like(frame_idx, float(cx))
        py = torch.full_like(frame_idx, float(cy))
        design = initial_model.design_matrix(px, py, frame_idx, temporal_basis=bt, ghost_map=ghost)
        r0x, r0y = initial_model._evaluate_design(design)
        del design
        # R0 alignment already processes up to 96 frames per patch at once.
        chunk = min(96, n_frames) if patch.is_cuda and patch_size == 512 else batch_size
        r0_patch = phase_shift_stack_inplace(patch, r0x, r0y, batch_size=chunk)
        del patch

        # ApplyBFactor to every R0-shifted patch first, then form the
        # leave-one-out reference from the filtered frames, exactly as in
        # Generate_CoeffSpline.
        frame_fft = torch.fft.rfft2(r0_patch)
        frame_fft = frame_fft * filt
        reference_fft = frame_fft.sum(dim=0, keepdim=True) - frame_fft
        cc = torch.fft.irfft2(reference_fft * torch.conj(frame_fft), s=(patch_size, patch_size))
        # Read only the centered CC window in native FFT order.
        cc_patch_major.append(cc[:, center[:, None], center[None, :]])
        del r0_patch, frame_fft, reference_fft, cc

        if (p + 1) % max(1, min(8, len(centers))) == 0 or p + 1 == len(centers):
            log(f"  generated residual CC maps {p + 1}/{len(centers)}")
    # [patch, frame, y, x] -> patch-major flat, matching C++ stack indexing.
    maps = torch.stack(cc_patch_major, dim=0)
    flat = maps.reshape(len(centers) * n_frames, cc_size, cc_size)
    return cc_maps_to_bicubic_coefficients(flat)


def refine_spline_on_cc_maps(
    prototype: SplineMotionModel,
    centers: np.ndarray,
    cc_coeff: Tensor,
    max_iterations: int,
) -> SplineMotionModel:
    """Optimize R1 controls on patch-major continuous CC-map splines."""
    n_frames = prototype.n_frames
    n_patches = len(centers)
    dtype = torch.float64
    cc_coeff = cc_coeff.to(dtype)
    cx = torch.as_tensor(centers[:, 0], dtype=dtype, device=cc_coeff.device)
    cy = torch.as_tensor(centers[:, 1], dtype=dtype, device=cc_coeff.device)
    # Match the C++ loss loop and stack indexing: patch outer, frame inner.
    x = cx[:, None].expand(n_patches, n_frames).reshape(-1)
    y = cy[:, None].expand(n_patches, n_frames).reshape(-1)
    t = torch.arange(n_frames, dtype=dtype, device=cc_coeff.device)[None, :].expand(n_patches, n_frames).reshape(-1)
    log("  building R1 spline design matrix")
    t0 = time.perf_counter()
    design = prototype.design_matrix(x, y, t).to(dtype)
    log(f"  built R1 design matrix in {time.perf_counter()-t0:.2f} s")
    n_control = design.shape[1]
    control_x = torch.zeros(n_control, dtype=dtype, device=cc_coeff.device, requires_grad=True)
    control_y = torch.zeros_like(control_x, requires_grad=True)
    half = torch.tensor((cc_coeff.shape[-1] - 2) / 2.0, dtype=dtype, device=cc_coeff.device)
    zero = torch.full((design.shape[0],), float(half), dtype=dtype, device=cc_coeff.device)
    with torch.no_grad():
        initial_loss = float((-sample_cc_bicubic(cc_coeff, zero, zero).sum()).item())
    tolerance_change = max(abs(initial_loss) / 1.0e6, 1.0e-12)
    optimizer = torch.optim.LBFGS(
        (control_x, control_y),
        lr=1.0,
        max_iter=max_iterations,
        history_size=min(max(20, 4 * n_control), 1000),
        tolerance_grad=1.0e-7,
        tolerance_change=tolerance_change,
        line_search_fn="strong_wolfe",
    )
    calls = 0

    def closure() -> Tensor:
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        sx = design @ control_x
        sy = design @ control_y
        sampled = sample_cc_bicubic(cc_coeff, sx + half, sy + half)
        loss = -sampled.sum()
        loss.backward()
        calls += 1
        return loss

    log(f"  R1 initial CC loss: {initial_loss:.6g}")
    log(f"  R1 objective-delta stop threshold: {tolerance_change:.6g}")
    if max_iterations > 0:
        optimizer.step(closure)
    with torch.no_grad():
        final_sx = design @ control_x
        final_sy = design @ control_y
        final_loss = float((-sample_cc_bicubic(cc_coeff, final_sx + half, final_sy + half).sum()).item())
    log(f"  R1 final CC loss: {final_loss:.6g} ({calls} closure evaluations)")
    return SplineMotionModel(
        control_x.detach().to(torch.float32).reshape(prototype.nz, prototype.ny, prototype.nx),
        control_y.detach().to(torch.float32).reshape(prototype.nz, prototype.ny, prototype.nx),
        prototype.knot_dx, prototype.knot_dy, prototype.knot_dose,
        prototype.exposure_per_frame, prototype.width, prototype.height, prototype.n_frames,
    )


def fit_patch_motion_model(
    model_type: str,
    aligned_stack: Tensor,
    centers: np.ndarray,
    patch_size: int,
    nx_patches: int,
    ny_patches: int,
    output_pixel_size: float,
    bfactor_angstrom_sq: float,
    maximum_shift_angstrom: float,
    termination_angstrom: float,
    max_iterations: int,
    patch_running_average: int,
    exposure_per_frame: float,
    mask_central_cross: bool,
    vertical_mask_size: int,
    horizontal_mask_size: int,
    spline_residual_refine: bool,
    spline_r1_iterations: int,
    ccmap_unitless_bfactor: Optional[float] = None,
    batch_size: int = 1,
) -> Tuple[MotionModel, Tensor, Tensor, Tensor]:
    log("Patch alignment, round 0")
    shifts_x, shifts_y = align_patches(
        aligned_stack, centers, patch_size, output_pixel_size, bfactor_angstrom_sq,
        maximum_shift_angstrom, termination_angstrom, max_iterations,
        patch_running_average, mask_central_cross, vertical_mask_size, horizontal_mask_size,
        batch_size,
    )
    bad = detect_bad_patch_trajectories(shifts_x, shifts_y)
    bad_indices = torch.nonzero(bad, as_tuple=False).flatten().detach().cpu().tolist()
    log(f"  outlier patches: {bad_indices if bad_indices else 'none'}")
    height, width = aligned_stack.shape[-2:]
    if model_type in {"linear", "quadratic"}:
        model = fit_polynomial_motion(model_type, centers, shifts_x, shifts_y, bad)
        return model, shifts_x, shifts_y, bad

    fixed_x, fixed_y = replace_bad_patch_trajectories(shifts_x, shifts_y, centers, bad)
    nx_ctrl, ny_ctrl, nz_ctrl, knot_dx, knot_dy, knot_dose, effective_exposure = choose_spline_geometry(
        nx_patches, ny_patches, aligned_stack.shape[0], exposure_per_frame, width, height
    )
    log(
        f"Spline controls x/y/time: {nx_ctrl} x {ny_ctrl} x {nz_ctrl}; "
        f"spacing {knot_dx:g}, {knot_dy:g} px, {knot_dose:g} dose"
    )
    initial = fit_spline_motion(
        centers, fixed_x, fixed_y, width, height,
        nx_ctrl, ny_ctrl, nz_ctrl, knot_dx, knot_dy, knot_dose, effective_exposure,
    )
    if not spline_residual_refine:
        return initial, shifts_x, shifts_y, bad

    log("Spline residual refinement on continuous 32 x 32 CC maps")
    if ccmap_unitless_bfactor is None:
        ccmap_unitless_bfactor = bfactor_angstrom_sq / (output_pixel_size * output_pixel_size)
    log(f"  R1 CC-map B-factor uses unitless value {ccmap_unitless_bfactor:.6g}")
    cc_coeff = generate_residual_cc_coefficients(
        aligned_stack, centers, patch_size, initial,
        float(ccmap_unitless_bfactor),
        cc_size=32,
        batch_size=batch_size,
    )
    residual_proto = SplineMotionModel(
        torch.zeros_like(initial.control_x), torch.zeros_like(initial.control_y),
        initial.knot_dx, initial.knot_dy, initial.knot_dose,
        initial.exposure_per_frame, initial.width, initial.height, initial.n_frames,
    )
    residual = refine_spline_on_cc_maps(residual_proto, centers, cc_coeff, spline_r1_iterations)
    total = SumMotionModel(initial, residual)
    # Return the independently aligned patch shifts, matching the C++ files
    # %04i_shift.txt.  Model-predicted R0/R1/GUI shifts are generated later
    # by save_motion_outputs().
    return total, shifts_x, shifts_y, bad


def _backward_inverse_warp(frame: Tensor, shift_x: Tensor, shift_y: Tensor, iterations: int = 4) -> Tensor:
    """Fixed-point inverse deformation; used for --warp-mode inverse/fallback."""
    height, width = frame.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=frame.device),
        torch.arange(width, dtype=torch.float32, device=frame.device),
        indexing="ij",
    )
    source_x = xx - shift_x
    source_y = yy - shift_y
    field = torch.stack((shift_x, shift_y), dim=0)[None]
    for _ in range(max(1, iterations)):
        gx = 2.0 * source_x / max(width - 1, 1) - 1.0
        gy = 2.0 * source_y / max(height - 1, 1) - 1.0
        sampled = F.grid_sample(field, torch.stack((gx, gy), dim=-1)[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
        source_x = xx - sampled[0]
        source_y = yy - sampled[1]
    gx = 2.0 * source_x / max(width - 1, 1) - 1.0
    gy = 2.0 * source_y / max(height - 1, 1) - 1.0
    return apply_grid_with_mean_fill(frame, torch.stack((gx, gy), dim=-1)[None])


def _batched_monotonic_interp(abscissa: Tensor, ordinates: Tensor, target_count: int) -> Tuple[Tensor, Tensor]:
    """Linear interpolation of many monotonic 1-D curves onto integer targets."""
    abscissa = abscissa.contiguous()
    ordinates = ordinates.contiguous()
    batch, length = abscissa.shape
    targets = torch.arange(target_count, dtype=abscissa.dtype, device=abscissa.device)[None].expand(batch, -1).contiguous()
    valid = (targets >= abscissa[:, :1]) & (targets <= abscissa[:, -1:])
    idx = torch.searchsorted(abscissa, targets, right=False)
    hi = idx.clamp(1, length - 1)
    lo = hi - 1
    x0 = torch.gather(abscissa, 1, lo)
    x1 = torch.gather(abscissa, 1, hi)
    z0 = torch.gather(ordinates, 1, lo)
    z1 = torch.gather(ordinates, 1, hi)
    denom = x1 - x0
    alpha = torch.where(torch.abs(denom) > 1.0e-12, (targets - x0) / denom, torch.zeros_like(denom))
    return z0 + alpha * (z1 - z0), valid


# Optional CUDA fast path for cisTEM scan-line interpolation. CuPy only
# compiles and launches the kernels. PyTorch owns all memory and the stream.
_USE_CUDA_WARP = True
_WARP_KERNELS = {}
_WARP_CUDA = r"""
// The map is monotone and usually close to the identity. Try a local
// estimate, but accept the bracket only if it is the exact lower_bound.
__device__ __forceinline__ int find_hi(const float* coord, int stride,
                                      int first, int last, int target) {
    int k = min(max(target, first), last);
    int p = __float2int_ru(float(k) + (float(target) - coord[k * stride]));
    p = min(max(p, first + 1), last);
    if (coord[(p - 1) * stride] < target && coord[p * stride] >= target)
        return p;
    int l = first + 1, r = last;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        if (coord[mid * stride] < target) l = mid + 1;
        else r = mid;
    }
    return l;
}

__device__ __forceinline__ float fraction(float t, float a, float b) {
    float d = b - a;
    return fabsf(d) > 1.e-12f ? (t - a) / d : 0.f;
}

extern "C" __global__ void scan_x(
    const float* image, const float* map_x, const float* map_y,
    const float* fill, float* temp, float* mapped_y, int* bad, int h, int w) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int i = r*w + c;
    const float* x = map_x + r*w;
    if (!isfinite(image[i]) || !isfinite(x[c]) || !isfinite(map_y[i]) || (c && x[c] <= x[c-1]))
        atomicExch(bad, 1);
    int hi = find_hi(x, 1, 0, w - 1, c);
    float a = fraction(float(c), x[hi-1], x[hi]);
    int j = r*w + hi;
    bool valid = (c >= x[0] && c <= x[w-1]);
    temp[i] = valid ? image[j-1] + a * (image[j] - image[j-1]) : *fill;
    // Preserve extrapolated Y coordinates even for invalid pixels inside
    // a column's valid span, as in the original two-pass algorithm.
    mapped_y[i] = map_y[j-1] + a * (map_y[j] - map_y[j-1]);
}

// One warp per column computes first/last valid rows. A single valid row
// and an empty column both fail the last > first test in scan_y.
extern "C" __global__ void find_spans(const float2* edges, int2* spans, int h, int w) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (c >= w) return;
    int lane = threadIdx.x % 32, first = h, last = -1;
    for (int r = lane; r < h; r += 32) {
        float2 e = edges[r];
        if (c >= e.x && c <= e.y) {
            first = min(first, r);
            last = r;
        }
    }
    for (int d = 16; d > 0; d /= 2) {
        first = min(first, __shfl_down_sync(0xffffffff, first, d));
        last = max(last, __shfl_down_sync(0xffffffff, last, d));
    }
    if (lane == 0) spans[c] = make_int2(first, last);
}

extern "C" __global__ void scan_y(
    const float* temp, const float* mapped_y, const int2* spans,
    const float* fill, float* out, int* bad, int h, int w) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int i = r*w + c;
    int first = spans[c].x, last = spans[c].y;
    if (last <= first) { out[i] = *fill; return; }
    const float* y = mapped_y + c;
    if (r >= first && r <= last &&
        (!isfinite(y[r*w]) || (r > first && y[r*w] <= y[(r-1)*w])))
        atomicExch(bad, 1);
    float y0 = y[first*w], y1 = y[last*w];
    if (r < y0 || r > y1) { out[i] = *fill; return; }
    // At equality torch.searchsorted(right=False) may select the last
    // virtual padded row. Its interpolation is significant for rounding.
    if (first > 0 && r == y0) {
        float span = 4.f * max(h, w) + 1.f;
        float a = fraction(float(r), y0 - span, y0);
        out[i] = *fill + a * (temp[first*w+c] - *fill);
        return;
    }
    int hi = find_hi(y, w, first, last, r);
    int j = hi*w + c;
    float a = fraction(float(r), y[(hi-1)*w], y[hi*w]);
    out[i] = temp[j-w] + a * (temp[j] - temp[j-w]);
}
"""


def _try_cuda_distort(frame: Tensor, shifted_map_x: Tensor, shifted_map_y: Tensor) -> Optional[Tensor]:
    """Return None to delegate unsupported or folded fields to the PyTorch path."""
    if frame.ndim != 2 or not frame.is_cuda:
        return None
    h, w = frame.shape
    if min(h, w) < 2 or max(h, w) >= (1 << 24) or h * w > 0x7fffffff:
        return None
    for t in (frame, shifted_map_x, shifted_map_y):
        if t.shape != frame.shape or t.dtype != torch.float32 or t.device != frame.device:
            return None
        if t.requires_grad and torch.is_grad_enabled():
            return None
    device_id = frame.device.index
    if device_id in _WARP_KERNELS and _WARP_KERNELS[device_id] is None:
        return None
    try:
        import cupy as cp
        with torch.cuda.device(frame.device), cp.cuda.Device(device_id):
            if device_id not in _WARP_KERNELS:
                # CuPy RawModule forces -ftz=true. Compile directly with
                # NVRTC so even subnormal values follow PyTorch arithmetic.
                binary, _ = cp.cuda.compiler.compile_using_nvrtc(
                    _WARP_CUDA,
                    options=("--fmad=false", "--prec-div=true", "--ftz=false"),
                )
                module = cp.cuda.function.Module()
                module.load(binary)
                _WARP_KERNELS[device_id] = tuple(
                    module.get_function(name) for name in ("scan_x", "find_spans", "scan_y")
                )
                log(f"Using CuPy CUDA scan-line interpolation on {frame.device}")
            scan_x, find_spans, scan_y = _WARP_KERNELS[device_id]
            stream = cp.cuda.ExternalStream(torch.cuda.current_stream(frame.device).cuda_stream)
            frame = frame.resolve_neg().contiguous()
            mx = shifted_map_x.resolve_neg().contiguous()
            my = shifted_map_y.resolve_neg().contiguous()
            fill = edge_mean(frame)
            edges = mx[:, ::w - 1].clone(memory_format=torch.contiguous_format)
            spans = torch.empty((w, 2), device=frame.device, dtype=torch.int32)
            temp, mapped_y, out = (torch.empty_like(frame) for _ in range(3))
            bad = torch.zeros((), dtype=torch.int32, device=frame.device)
            size = (np.int32(h), np.int32(w))
            grid = ((w + 63) // 64, (h + 3) // 4)
            block = (64, 4)

            def args(*tensors):
                return tuple(np.uint64(t.data_ptr()) for t in tensors) + size

            scan_x(grid, block, args(frame, mx, my, fill, temp, mapped_y, bad), stream=stream)
            find_spans(((w + 7) // 8,), (256,), args(edges, spans), stream=stream)
            scan_y(grid, block, args(temp, mapped_y, spans, fill, out, bad), stream=stream)
            return None if bad.item() else out
    except Exception as exc:
        _WARP_KERNELS[device_id] = None
        log(f"CuPy scan-line interpolation unavailable on {frame.device}, using PyTorch: {exc}")
        return None



def cistem_forward_distort(frame: Tensor, shifted_map_x: Tensor, shifted_map_y: Tensor) -> Tensor:
    """GPU port of Image::Distortion's X-then-Y forward scan-line interpolation."""
    height, width = frame.shape
    if _USE_CUDA_WARP and frame.is_cuda:
        result = _try_cuda_distort(frame, shifted_map_x, shifted_map_y)
        if result is not None:
            return result
    if bool(((shifted_map_x[:, 1:] - shifted_map_x[:, :-1]) <= 0).any()):
        log("WARNING: non-monotonic X deformation; falling back to inverse warping")
        yy, xx = torch.meshgrid(torch.arange(height, device=frame.device), torch.arange(width, device=frame.device), indexing="ij")
        return _backward_inverse_warp(frame, shifted_map_x - xx, shifted_map_y - yy)

    temp, valid_x = _batched_monotonic_interp(shifted_map_x, frame, width)
    mapped_y, _ = _batched_monotonic_interp(shifted_map_x, shifted_map_y, width)
    fill = edge_mean(frame)
    temp = torch.where(valid_x, temp, fill)

    valid_cols = valid_x.T  # [width,height]
    yseq = mapped_y.T.contiguous()
    zseq = temp.T.contiguous()
    counts = valid_cols.sum(dim=1)
    usable = counts >= 2
    first = valid_cols.to(torch.int64).argmax(dim=1)
    last = height - 1 - torch.flip(valid_cols, dims=(1,)).to(torch.int64).argmax(dim=1)
    rows = torch.arange(height, device=frame.device)[None].expand(width, -1)
    first_y = yseq.gather(1, first[:, None])
    last_y = yseq.gather(1, last[:, None])
    span = float(max(height, width) * 4 + 1)
    yseq_safe = torch.where(rows < first[:, None], first_y - (first[:, None] - rows).to(yseq.dtype) * span, yseq)
    yseq_safe = torch.where(rows > last[:, None], last_y + (rows - last[:, None]).to(yseq.dtype) * span, yseq_safe)
    inside = (rows >= first[:, None]) & (rows <= last[:, None])
    monotonic_inside = torch.where(inside[:, 1:] & inside[:, :-1], yseq_safe[:, 1:] - yseq_safe[:, :-1], torch.ones_like(yseq_safe[:, 1:]))
    if bool((monotonic_inside[usable] <= 0).any()):
        log("WARNING: non-monotonic Y deformation; falling back to inverse warping")
        yy, xx = torch.meshgrid(torch.arange(height, device=frame.device), torch.arange(width, device=frame.device), indexing="ij")
        return _backward_inverse_warp(frame, shifted_map_x - xx, shifted_map_y - yy)

    out_t, valid_y = _batched_monotonic_interp(yseq_safe, zseq, height)
    targets_y = torch.arange(height, dtype=yseq.dtype, device=frame.device)[None]
    valid_y &= usable[:, None] & (targets_y >= first_y) & (targets_y <= last_y)
    out_t = torch.where(valid_y, out_t, fill)
    return out_t.T.contiguous()


def fourier_shift_image(frame: Tensor, shift_x: float, shift_y: float) -> Tensor:
    """Apply a single-image Fourier PhaseShift."""
    sx = torch.tensor([float(shift_x)], dtype=torch.float32, device=frame.device)
    sy = torch.tensor([float(shift_y)], dtype=torch.float32, device=frame.device)
    return phase_shift_stack(frame, sx, sy, batch_size=1)


def warp_frame_with_motion(
    frame: Tensor,
    global_shift_x_output_px: float,
    global_shift_y_output_px: float,
    local_model: Optional[MotionModel],
    frame_index: int,
    output_width: int,
    output_height: int,
    warp_mode: str,
) -> Tensor:
    """Correct a raw-resolution frame in the same order as unbend.cpp.

    unbend first applies the full-frame shift to the raw/super-resolution frame
    using Fourier PhaseShift.  The local R0/R1 map is then applied with
    Image::Distortion.  Keeping these two steps separate avoids applying the
    global sub-pixel translation with the real-space scan-line interpolator.
    All global shifts are supplied in output pixels and converted to raw pixels
    using the x/y binning factors.
    """
    height, width = frame.shape
    scale_x = width / output_width
    scale_y = height / output_height

    globally_shifted = fourier_shift_image(
        frame,
        global_shift_x_output_px * scale_x,
        global_shift_y_output_px * scale_y,
    )

    if local_model is None:
        return globally_shifted

    lx, ly = local_model.evaluate_grid(
        height,
        width,
        frame_index,
        coordinate_scale_x=scale_x,
        coordinate_scale_y=scale_y,
        device=frame.device,
    )
    sx = lx * scale_x
    sy = ly * scale_y
    if warp_mode == "inverse":
        return _backward_inverse_warp(globally_shifted, sx, sy)
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=frame.device),
        torch.arange(width, dtype=torch.float32, device=frame.device),
        indexing="ij",
    )
    return cistem_forward_distort(globally_shifted, xx + sx, yy + sy)


def warp_output_frame_with_local_motion(
    globally_aligned_frame: Tensor,
    local_model: MotionModel,
    frame_index: int,
    warp_mode: str,
) -> Tensor:
    height, width = globally_aligned_frame.shape
    lx, ly = local_model.evaluate_grid(height, width, frame_index, device=globally_aligned_frame.device)
    if warp_mode == "inverse":
        return _backward_inverse_warp(globally_aligned_frame, lx, ly)
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=globally_aligned_frame.device),
        torch.arange(width, dtype=torch.float32, device=globally_aligned_frame.device),
        indexing="ij",
    )
    return cistem_forward_distort(globally_aligned_frame, xx + lx, yy + ly)

def voltage_scale(voltage_kv: float) -> float:
    if abs(voltage_kv - 300.0) < 1.0:
        return 1.0
    if abs(voltage_kv - 200.0) < 1.0:
        return 0.8
    if abs(voltage_kv - 100.0) < 1.0:
        return 0.532
    raise ValueError("cisTEM dose weighting supports 100, 200, or 300 kV")


def _critical_dose_rfft(
    height: int,
    width: int,
    pixel_size: float,
    voltage_kv: float,
    device: torch.device,
) -> Tensor:
    fy, fx = rfft_frequency_grids(height, width, device)
    spatial_frequency = torch.sqrt(fx.square() + fy.square()) / pixel_size
    scale = voltage_scale(voltage_kv)
    critical = torch.empty_like(spatial_frequency)
    nonzero = spatial_frequency > 0
    critical[nonzero] = (
        0.24499 * spatial_frequency[nonzero].pow(-1.6649) + 2.8141
    ) * scale
    critical[~nonzero] = torch.inf
    return critical


def dose_filter_rfft(
    height: int, width: int, pixel_size: float, dose_finish: float,
    voltage_kv: float, device: torch.device, *, critical: Optional[Tensor] = None,
) -> Tensor:
    if critical is None:
        critical = _critical_dose_rfft(height, width, pixel_size, voltage_kv, device)
    filt = torch.exp(-0.5 * dose_finish / critical)
    filt[0, 0] = 1.0
    return filt


def create_mrc_stack_writer(filename: str, shape: Tuple[int, int, int], pixel_size: float):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = mrcfile.new_mmap(
        str(path),
        shape=shape,
        mrc_mode=2,
        overwrite=True,
    )
    writer.voxel_size = pixel_size
    return writer


def write_mrc_image(filename: str, image: np.ndarray, pixel_size: float) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(np.asarray(image, dtype=np.float32))
        mrc.voxel_size = pixel_size  # set_data() has already updated statistics.

def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    checksum = binascii.crc32(chunk_type)
    checksum = binascii.crc32(payload, checksum) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", checksum)


def write_rgb_png(filename: str | Path, rgb: np.ndarray) -> None:
    """Write an 8-bit RGB PNG using only Python standard-library PNG primitives."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("write_rgb_png expects a uint8 array with shape [H,W,3]")
    image = np.ascontiguousarray(image)
    height, width, _ = image.shape
    if height < 1 or width < 1:
        raise ValueError("PNG dimensions must be positive")

    # PNG filter type 0 (None) is prepended to every scan line.
    scanlines = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    encoded = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)


def _display_bin_mean(image: np.ndarray, binning: int) -> np.ndarray:
    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("Patch displacement background must be a 2-D image")
    factor = max(1, int(binning))
    if factor == 1:
        return source.copy()
    height, width = source.shape
    factor = min(factor, height, width)
    out_h = max(1, height // factor)
    out_w = max(1, width // factor)
    trimmed = source[: out_h * factor, : out_w * factor]
    return trimmed.reshape(out_h, factor, out_w, factor).mean(axis=(1, 3))


def _grayscale_uint8_for_display(image: np.ndarray) -> np.ndarray:
    source = np.asarray(image, dtype=np.float32)
    finite = source[np.isfinite(source)]
    if finite.size == 0:
        return np.zeros(source.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, (1.0, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(finite.min())
        hi = float(finite.max())
    if hi <= lo:
        return np.full(source.shape, 127, dtype=np.uint8)
    scaled = (source - lo) * (255.0 / (hi - lo))
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _motion_model_device(model: MotionModel) -> torch.device:
    if isinstance(model, PolynomialMotionModel):
        return model.coeff_x.device
    if isinstance(model, SplineMotionModel):
        return model.control_x.device
    if isinstance(model, SumMotionModel):
        return _motion_model_device(model.first)
    return torch.device("cpu")


def _model_patch_displacement_at_frame(
    model: MotionModel,
    centers: np.ndarray,
    frame_index: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate smoothed local displacement relative to frame 0."""
    device = _motion_model_device(model)
    x = torch.as_tensor(centers[:, 0], dtype=torch.float32, device=device)
    y = torch.as_tensor(centers[:, 1], dtype=torch.float32, device=device)
    t0 = torch.zeros_like(x)
    tf = torch.full_like(x, float(frame_index))
    with torch.no_grad():
        sx0, sy0 = model.evaluate_points(x, y, t0)
        sxf, syf = model.evaluate_points(x, y, tf)
    dx = (sxf - sx0).detach().cpu().numpy()
    dy = (syf - sy0).detach().cpu().numpy()
    return dx, dy


def _draw_red_outline(
    rgb: np.ndarray,
    center_x: float,
    center_y: float,
    half_width: float,
    half_height: float,
    line_width: int = 2,
) -> None:
    height, width, _ = rgb.shape
    x0 = max(0, min(width - 1, round_nearest(center_x - half_width)))
    x1 = max(0, min(width - 1, round_nearest(center_x + half_width)))
    y0 = max(0, min(height - 1, round_nearest(center_y - half_height)))
    y1 = max(0, min(height - 1, round_nearest(center_y + half_height)))
    if x1 < x0 or y1 < y0:
        return
    thickness = max(1, int(line_width))
    red = np.asarray([255, 0, 0], dtype=np.uint8)
    rgb[y0 : min(y0 + thickness, y1 + 1), x0 : x1 + 1] = red
    rgb[max(y1 - thickness + 1, y0) : y1 + 1, x0 : x1 + 1] = red
    rgb[y0 : y1 + 1, x0 : min(x0 + thickness, x1 + 1)] = red
    rgb[y0 : y1 + 1, max(x1 - thickness + 1, x0) : x1 + 1] = red


def write_patch_displacement_png(
    filename: str | Path,
    final_image: np.ndarray,
    centers: np.ndarray,
    patch_size: int,
    model: MotionModel,
    frame_index: int,
    display_binning: int = 8,
) -> None:
    """Overlay one frame's smoothed patch boxes on the fixed final sum.

    The background is the already-generated final corrected sum. Only rectangle
    positions move; their interiors remain the original grayscale background.
    No trajectory or external plotting/image library is used.
    """
    background = np.asarray(final_image, dtype=np.float32)
    display = _display_bin_mean(background, display_binning)
    gray = _grayscale_uint8_for_display(display)
    rgb = np.repeat(gray[..., None], 3, axis=2)

    dx, dy = _model_patch_displacement_at_frame(model, centers, frame_index)
    scale_x = display.shape[1] / max(background.shape[1], 1)
    scale_y = display.shape[0] / max(background.shape[0], 1)
    half_width = max(1.0, 0.5 * float(patch_size) * scale_x)
    half_height = max(1.0, 0.5 * float(patch_size) * scale_y)

    for patch_index in range(centers.shape[0]):
        center_x = (float(centers[patch_index, 0]) + float(dx[patch_index])) * scale_x
        center_y = (float(centers[patch_index, 1]) + float(dy[patch_index])) * scale_y
        _draw_red_outline(rgb, center_x, center_y, half_width, half_height, line_width=2)

    write_rgb_png(filename, rgb)



def final_sum_and_optional_frames(
    movie: MovieSource,
    globally_aligned_output: Optional[Tensor],
    global_x: Tensor,
    global_y: Tensor,
    local_model: Optional[MotionModel],
    output_height: int,
    output_width: int,
    output_pixel_size: float,
    first_frame: int,
    last_frame: int,
    dose_filter_enabled: bool,
    restore_power: bool,
    voltage_kv: float,
    exposure_per_frame: float,
    pre_exposure: float,
    warp_domain: str,
    warp_mode: str,
    aligned_frames_filename: Optional[str],
    shifted_raw_cache: Optional[Tensor] = None,
) -> Tensor:
    writer = None
    if aligned_frames_filename:
        writer = create_mrc_stack_writer(
            aligned_frames_filename,
            (movie.n_frames, output_height, output_width),
            output_pixel_size,
        )

    sum_fft = torch.zeros(
        (output_height, output_width // 2 + 1),
        dtype=torch.complex64,
        device=movie.device,
    )
    sum_squares = torch.zeros(
        (output_height, output_width // 2 + 1),
        dtype=torch.float32,
        device=movie.device,
    )

    try:
        critical = (_critical_dose_rfft(output_height, output_width, output_pixel_size,
                                        voltage_kv, movie.device)
                    if dose_filter_enabled else None)
        for i in range(movie.n_frames):
            if writer is None and not first_frame <= i + 1 <= last_frame:
                continue
            if local_model is None:
                if globally_aligned_output is None:
                    raise RuntimeError("globally_aligned_output is required when no local model is used")
                corrected = globally_aligned_output[i]
            elif warp_domain == "output":
                if globally_aligned_output is None:
                    raise RuntimeError("globally_aligned_output is required for --warp-domain output")
                corrected = warp_output_frame_with_local_motion(
                    globally_aligned_output[i], local_model, i, warp_mode
                )
            elif shifted_raw_cache is not None:
                # This path is enabled only at bin 1. The cached frame still
                # includes its DC term; remove it only AFTER the local warp.
                corrected = warp_output_frame_with_local_motion(
                    shifted_raw_cache[i], local_model, i, warp_mode
                )
                corrected = corrected - corrected.mean()
            else:
                raw = movie.frame(i, remove_mean=True)
                warped_raw = warp_frame_with_motion(
                    raw,
                    float(global_x[i].item()),
                    float(global_y[i].item()),
                    local_model,
                    i,
                    output_width,
                    output_height,
                    warp_mode,
                )
                corrected = centered_fourier_resample(warped_raw, output_height, output_width)
                corrected = corrected - corrected.mean()

            spectrum = torch.fft.rfft2(corrected)
            output_for_writer = corrected
            if dose_filter_enabled and first_frame <= i + 1 <= last_frame:
                finish_dose = pre_exposure + (i + 1) * exposure_per_frame
                filt = dose_filter_rfft(
                    output_height,
                    output_width,
                    output_pixel_size,
                    finish_dose,
                    voltage_kv,
                    movie.device, critical=critical,
                )
                weighted = spectrum * filt
                sum_fft += weighted
                sum_squares += filt.square()
                if writer is not None:
                    output_for_writer = torch.fft.irfft2(
                        weighted, s=(output_height, output_width)
                    )
            elif first_frame <= i + 1 <= last_frame:
                sum_fft += spectrum

            if writer is not None:
                writer.data[i] = output_for_writer.detach().cpu().numpy().astype(np.float32, copy=False)
            if (i + 1) % 10 == 0 or i + 1 == movie.n_frames:
                log(f"  corrected/summed {i + 1}/{movie.n_frames} frames")

        if dose_filter_enabled and restore_power:
            sum_fft = torch.where(
                sum_squares > 0,
                sum_fft / torch.sqrt(sum_squares.clamp_min(EPS)),
                sum_fft,
            )
        return torch.fft.irfft2(sum_fft, s=(output_height, output_width)).real
    finally:
        if writer is not None:
            writer.update_header_stats()
            writer.flush()
            writer.close()



def _write_numeric_grid(path: Path, grid: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in grid:
            for value in row:
                f.write(f"{float(value):.8f}\t")
            f.write("\n")


def _evaluate_model_on_patch_centers(model: MotionModel, centers: np.ndarray, n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return [frame, patch] model predictions in output pixels."""
    device = None
    if isinstance(model, PolynomialMotionModel):
        device = model.coeff_x.device
    elif isinstance(model, SplineMotionModel):
        device = model.control_x.device
    elif isinstance(model, SumMotionModel):
        first = model.first
        if isinstance(first, PolynomialMotionModel):
            device = first.coeff_x.device
        elif isinstance(first, SplineMotionModel):
            device = first.control_x.device
    device = device or torch.device("cpu")
    n_patches = centers.shape[0]
    cx = torch.as_tensor(centers[:, 0], dtype=torch.float32, device=device)
    cy = torch.as_tensor(centers[:, 1], dtype=torch.float32, device=device)
    x = cx[None].expand(n_frames, n_patches).reshape(-1)
    y = cy[None].expand(n_frames, n_patches).reshape(-1)
    t = torch.arange(n_frames, dtype=torch.float32, device=device)[:, None].expand(n_frames, n_patches).reshape(-1)
    with torch.no_grad():
        sx, sy = model.evaluate_points(x, y, t)
    return sx.reshape(n_frames, n_patches).detach().cpu().numpy(), sy.reshape(n_frames, n_patches).detach().cpu().numpy()


def _flatten_spline_control_cistem_order(control: Tensor) -> np.ndarray:
    """C++ Control1d order: for each spatial control y,x, list all z controls."""
    return control.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1)


def _write_control_file(path: Path, control_x: Tensor, control_y: Tensor) -> None:
    joined = np.concatenate((_flatten_spline_control_cistem_order(control_x), _flatten_spline_control_cistem_order(control_y)))
    np.savetxt(path, joined, fmt="%.12g")


def _write_patch_alignment_shift_files(output_dir: Path, patch_x: np.ndarray, patch_y: np.ndarray) -> None:
    """C++ patch-alignment output: %04i_shift.txt, one patch time-series per file."""
    n_frames, n_patches = patch_x.shape
    for pidx in range(n_patches):
        path = output_dir / f"{pidx:04d}_shift.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Patch {pidx} shifts\n")
            for frame in range(n_frames):
                f.write(f"{float(patch_x[frame, pidx]):.8f}\t{float(patch_y[frame, pidx]):.8f}\t\n")


def _write_model_frame_grids(
    output_dir: Path,
    prefix_x: str,
    prefix_y: str,
    pred_x: np.ndarray,
    pred_y: np.ndarray,
    nx_patches: int,
    ny_patches: int,
) -> None:
    """C++ write_shifts/write_linear_shifts format: one patch-grid file per frame."""
    n_frames, n_patches = pred_x.shape
    if n_patches != nx_patches * ny_patches:
        raise ValueError("patch grid dimensions do not match prediction arrays")
    for frame in range(n_frames):
        grid_x = pred_x[frame].reshape(ny_patches, nx_patches)
        grid_y = pred_y[frame].reshape(ny_patches, nx_patches)
        _write_numeric_grid(output_dir / f"{frame:04d}{prefix_x}ccmap.txt", grid_x)
        _write_numeric_grid(output_dir / f"{frame:04d}{prefix_y}ccmap.txt", grid_y)


def _write_patch_shift_gui(
    output_dir: Path,
    centers: np.ndarray,
    total_x: np.ndarray,
    total_y: np.ndarray,
    subtract_frame0: bool,
) -> None:
    """C++ write_shifts_forGUI* format.

    For spline, original write_shifts_forGUI writes R0+R1 minus each patch's
    frame-0 offset.  For linear/quadratic, original write_shifts_forGUI_* writes
    the model value directly.
    """
    n_frames, n_patches = total_x.shape
    path = output_dir / "patch_shift.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Patch number & Frame number\n")
        f.write(f"{n_patches}\t{n_frames}\n")
        for pidx in range(n_patches):
            f.write(f"# Patch {pidx}\n")
            f.write(f"{float(centers[pidx, 0]):.8f}\t{float(centers[pidx, 1]):.8f}\n")
            x0 = float(total_x[0, pidx]) if subtract_frame0 else 0.0
            y0 = float(total_y[0, pidx]) if subtract_frame0 else 0.0
            for frame in range(n_frames):
                f.write(f"{float(total_x[frame, pidx] - x0):.8f}\t{float(total_y[frame, pidx] - y0):.8f}\n")


def save_motion_outputs(
    output_dir: Path,
    input_filename: str,
    output_pixel_size: float,
    global_x: Tensor,
    global_y: Tensor,
    centers: Optional[np.ndarray],
    patch_x: Optional[Tensor],
    patch_y: Optional[Tensor],
    bad_patches: Optional[Tensor],
    model: Optional[MotionModel],
    patch_grid_shape: Optional[Tuple[int, int]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    global_angstrom = torch.stack((global_x, global_y), dim=1).detach().cpu().numpy() * output_pixel_size
    np.savetxt(output_dir / "fullframe_shift.txt", global_angstrom, fmt="%.8f", header=f"X/Y shifts in Angstrom for {input_filename}")

    raw_px = raw_py = None
    if centers is not None and patch_x is not None and patch_y is not None:
        raw_px = patch_x.detach().cpu().numpy()
        raw_py = patch_y.detach().cpu().numpy()
        bad_np = None if bad_patches is None else bad_patches.detach().cpu().numpy().astype(np.uint8)
        _write_patch_alignment_shift_files(output_dir, raw_px, raw_py)
        if bad_np is not None:
            np.savetxt(output_dir / "outliers.txt", np.flatnonzero(bad_np), fmt="%d")
    else:
        bad_np = None

    if centers is None or model is None:
        if raw_px is not None:
            np.savez_compressed(
                output_dir / "patch_motion.npz",
                centers_xy_pixels=centers,
                observed_shifts_x_pixels=raw_px,
                observed_shifts_y_pixels=raw_py,
                bad_patch_mask=bad_np,
                output_pixel_size=np.float32(output_pixel_size),
            )
        return

    n_frames = int(global_x.numel())
    if patch_grid_shape is None:
        xs = np.unique(np.round(centers[:, 0], 6))
        ys = np.unique(np.round(centers[:, 1], 6))
        nx_patches, ny_patches = int(xs.size), int(ys.size)
    else:
        nx_patches, ny_patches = patch_grid_shape
    if nx_patches * ny_patches != centers.shape[0]:
        raise ValueError("patch_grid_shape does not match number of centers")

    model_payload = {"model_class": np.array(type(model).__name__)}

    predicted_total_x = predicted_total_y = None
    predicted_r0_x = predicted_r0_y = None
    predicted_r1_x = predicted_r1_y = None

    if isinstance(model, PolynomialMotionModel):
        predicted_total_x, predicted_total_y = _evaluate_model_on_patch_centers(model, centers, n_frames)
        # Original linear/quadratic model writes only the fitted model with _R0 prefix.
        _write_model_frame_grids(output_dir, "_shiftx_R0", "_shifty_R0", predicted_total_x, predicted_total_y, nx_patches, ny_patches)
        _write_patch_shift_gui(output_dir, centers, predicted_total_x, predicted_total_y, subtract_frame0=False)
        model_payload.update(model_type=np.array(model.model_type), coeff_x=model.coeff_x.detach().cpu().numpy(), coeff_y=model.coeff_y.detach().cpu().numpy())
    elif isinstance(model, SplineMotionModel):
        predicted_r0_x, predicted_r0_y = _evaluate_model_on_patch_centers(model, centers, n_frames)
        predicted_total_x, predicted_total_y = predicted_r0_x, predicted_r0_y
        _write_model_frame_grids(output_dir, "_shiftx_R0", "_shifty_R0", predicted_r0_x, predicted_r0_y, nx_patches, ny_patches)
        _write_patch_shift_gui(output_dir, centers, predicted_total_x, predicted_total_y, subtract_frame0=True)
        _write_control_file(output_dir / "Control_R0.txt", model.control_x, model.control_y)
        model_payload.update(
            control_x=model.control_x.detach().cpu().numpy(),
            control_y=model.control_y.detach().cpu().numpy(),
            spline_geometry=np.array([model.knot_dx, model.knot_dy, model.knot_dose, model.exposure_per_frame, model.width, model.height, model.n_frames]),
        )
    elif isinstance(model, SumMotionModel) and isinstance(model.first, SplineMotionModel) and isinstance(model.second, SplineMotionModel):
        predicted_r0_x, predicted_r0_y = _evaluate_model_on_patch_centers(model.first, centers, n_frames)
        predicted_r1_x, predicted_r1_y = _evaluate_model_on_patch_centers(model.second, centers, n_frames)
        predicted_total_x = predicted_r0_x + predicted_r1_x
        predicted_total_y = predicted_r0_y + predicted_r1_y
        _write_model_frame_grids(output_dir, "_shiftx_R0", "_shifty_R0", predicted_r0_x, predicted_r0_y, nx_patches, ny_patches)
        _write_model_frame_grids(output_dir, "_shiftx_R1", "_shifty_R1", predicted_r1_x, predicted_r1_y, nx_patches, ny_patches)
        _write_patch_shift_gui(output_dir, centers, predicted_total_x, predicted_total_y, subtract_frame0=True)
        _write_control_file(output_dir / "Control_R0.txt", model.first.control_x, model.first.control_y)
        _write_control_file(output_dir / "Control_R1.txt", model.second.control_x, model.second.control_y)
        model_payload.update(
            control_x_round0=model.first.control_x.detach().cpu().numpy(),
            control_y_round0=model.first.control_y.detach().cpu().numpy(),
            control_x_round1=model.second.control_x.detach().cpu().numpy(),
            control_y_round1=model.second.control_y.detach().cpu().numpy(),
            spline_geometry=np.array([model.first.knot_dx, model.first.knot_dy, model.first.knot_dose, model.first.exposure_per_frame, model.first.width, model.first.height, model.first.n_frames]),
        )
    else:
        predicted_total_x, predicted_total_y = _evaluate_model_on_patch_centers(model, centers, n_frames)
        _write_patch_shift_gui(output_dir, centers, predicted_total_x, predicted_total_y, subtract_frame0=False)

    np.savez_compressed(
        output_dir / "patch_motion.npz",
        centers_xy_pixels=centers,
        observed_shifts_x_pixels=raw_px,
        observed_shifts_y_pixels=raw_py,
        model_total_x_pixels=predicted_total_x,
        model_total_y_pixels=predicted_total_y,
        model_r0_x_pixels=predicted_r0_x,
        model_r0_y_pixels=predicted_r0_y,
        model_r1_x_pixels=predicted_r1_x,
        model_r1_y_pixels=predicted_r1_y,
        bad_patch_mask=bad_np,
        output_pixel_size=np.float32(output_pixel_size),
        patch_grid_shape=np.asarray([nx_patches, ny_patches], dtype=np.int32),
    )
    np.savez_compressed(output_dir / "motion_model.npz", **model_payload)

def validate_arguments(args: argparse.Namespace, n_frames: int) -> None:
    if args.pixel_size <= 0:
        raise ValueError("--pixel-size must be positive")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be >= 1")
    if args.align_batch < 1:
        raise ValueError("--align-batch must be >= 1")
    if args.output_binning < 1.0:
        raise ValueError("--output-binning must be >= 1")
    if args.running_average > 1 and args.running_average % 2 == 0:
        raise ValueError("--running-average must be odd")
    if args.patch_running_average > 1 and args.patch_running_average % 2 == 0:
        raise ValueError("--patch-running-average must be odd")
    if args.first_frame < 1:
        raise ValueError("--first-frame is 1-based and must be >= 1")
    if args.last_frame == 0:
        args.last_frame = n_frames
    if args.last_frame > n_frames:
        args.last_frame = n_frames
    if args.first_frame > args.last_frame:
        raise ValueError("--first-frame must not exceed --last-frame")
    if args.dose_filter and args.exposure_per_frame <= 0:
        raise ValueError("--exposure-per-frame must be > 0 when dose filtering is enabled")
    if (args.patch_num_x > 0) != (args.patch_num_y > 0):
        raise ValueError("Specify both --patch-num-x and --patch-num-y, or neither")
    if args.patch_correction and n_frames < 4:
        raise ValueError("Patch distortion correction requires at least four frames")
    if args.spline_r1_iterations < 1:
        raise ValueError("--spline-r1-iterations must be >= 1")
    if args.patch_plot_frame < 0 or args.patch_plot_frame > n_frames:
        raise ValueError("--patch-plot-frame must be 0 (last) or a valid 1-based frame number")
    if args.patch_plot_binning < 1:
        raise ValueError("--patch-plot-binning must be >= 1")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "GPU PyTorch motion correction and patch-based distortion correction "
            "for MRC/TIFF/EER movies, with persistent one-stack-per-GPU batch scheduling."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"unbend_pytorch_v2_fast EER {EER_SUPPORT_VERSION}")
    parser.add_argument(
        "input",
        help=(
            "Input MRC/MRCS, TIFF, or EER movie, or a quoted glob such as "
            "'*.eer'. A glob/batch uses OUTPUT as a directory."
        ),
    )
    parser.add_argument(
        "output",
        help=(
            "Single input: exact output MRC filename. Glob/multi-device input: "
            "output directory containing one MRC sum per input stack."
        ),
    )
    parser.add_argument(
        "--pixel-size",
        type=float,
        required=True,
        help="Input frame pixel size in Angstrom, including EER after rendering; "
             "use --eer-pixel-size-mode physical to specify the detector pixel size instead",
    )
    parser.add_argument("--output-binning", type=float, default=1.0)
    parser.add_argument(
        "--eer-grouping", type=int, default=40,
        help="EER hardware frames summed into one processing frame (1..65535)",
    )
    parser.add_argument(
        "--eer-upsampling", type=int, choices=(1, 2), default=1,
        help="EER rendering: 1 = physical pixels, 2 = 2x linear super-resolution",
    )
    parser.add_argument(
        "--eer-pixel-size-mode", choices=("rendered", "physical"), default="rendered",
        help="EER --pixel-size convention: rendered matches TIFF/MRC input pixels; "
             "physical divides by --eer-upsampling (the EER v1.0.0 convention)",
    )
    parser.add_argument(
        "--eer-remainder", choices=("drop", "error"), default="drop",
        help="EER trailing incomplete group: drop with a log message, or stop with an error",
    )
    parser.add_argument(
        "--eer-cache", choices=("stream", "cpu", "gpu"), default="stream",
        help="EER grouped uint16 counts: render on demand, cache in RAM, or cache on CUDA; "
             "cache allocation failure falls back to streaming. Decoding itself stays on CPU",
    )
    parser.add_argument(
        "--eer-gain-mode", choices=("multiply", "relion"), default="multiply",
        help="EER only: multiply preserves the existing --gain convention; relion uses "
             "mean(gain)/gain for non-.gain references and multiplication for .gain TIFF. "
             "Applied after grouping, without flips",
    )

    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument(
        "--device",
        default="auto",
        help=(
            "Single-device selection: auto, cpu, cuda, cuda:0, ... . In glob "
            "mode, auto uses all visible CUDA GPUs (or one CPU worker)."
        ),
    )
    device_group.add_argument(
        "--devices",
        default=None,
        metavar="DEVICE,DEVICE,...",
        help=(
            "Explicit persistent-worker devices, e.g. cuda:0,cuda:1,cuda:2. "
            "CPU entries are accepted for scheduler testing."
        ),
    )
    device_group.add_argument(
        "--gpu-ids",
        default=None,
        metavar="IDS",
        help=(
            "CUDA shorthand for persistent workers: 0,1,2,3; 0-3; or all. "
            "IDs are logical after CUDA_VISIBLE_DEVICES is applied."
        ),
    )
    parser.add_argument(
        "--worker-cpu-threads",
        type=int,
        default=0,
        help=(
            "CPU threads per persistent batch worker; 0 chooses automatically, "
            "capped by --cpu-threads and four threads per worker."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        default="_unbend.mrc",
        help="Filename suffix appended to each input stem in glob/batch mode",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="In batch mode, skip output MRC files larger than the 1024-byte header",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep other persistent workers running after one movie fails",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print a parent-process batch progress line every N completed movies; 0 disables",
    )

    parser.add_argument(
        "--reuse-frames", action=argparse.BooleanOptionalAction, default=True,
        help="Cache CUDA TIFF frames at bin 1 for raw patch correction if memory permits. "
             "Use --no-reuse-frames for the lowest peak memory.",
    )
    parser.add_argument(
        "--cuda-warp", action=argparse.BooleanOptionalAction, default=True,
        help="Use optional CuPy/NVRTC for CUDA cisTEM scan-line interpolation. "
             "--no-cuda-warp retains the PyTorch implementation.",
    )
    parser.add_argument(
        "--tiff-decoder",
        choices=("auto", "nvtiff", "cpu"),
        default="auto",
        help=(
            "TIFF decode backend. auto/nvtiff attempts nvTIFF on CUDA and permanently "
            "falls back to tifffile/imagecodecs after any failure or CUDA OOM"
        ),
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help=(
            "PyTorch CPU threads in single-device mode, and the upper bound used "
            "for automatic per-worker thread selection"
        ),
    )
    parser.add_argument(
        "--align-batch",
        type=int,
        default=1,
        help=(
            "Frames per FFT/correlation batch during alignment. Use 1 for lowest "
            "memory; larger values are faster but use more memory."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Single input: directory for shift/model/log files. Batch input: root "
            "directory; a separate INPUT_STEM_unbend subdirectory is created. "
            "A template containing {stem} and/or {index} is also accepted."
        ),
    )
    parser.add_argument(
        "--write-log-files",
        action="store_true",
        help=(
            "Write full-frame, patch, spline-control, patch_shift.txt, and NPZ "
            "log/model files. Default is off."
        ),
    )

    parser.add_argument(
        "--minimum-shift",
        type=float,
        default=2.0,
        help="Initial inner search radius in Angstrom",
    )
    parser.add_argument(
        "--maximum-shift",
        type=float,
        default=100.0,
        help="Per-iteration outer search radius in Angstrom",
    )
    parser.add_argument(
        "--termination",
        type=float,
        default=None,
        help="Convergence threshold in Angstrom",
    )
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument(
        "--bfactor",
        type=float,
        default=1500.0,
        help="Alignment low-pass B-factor in A^2",
    )
    parser.add_argument("--running-average", type=int, default=1)
    parser.add_argument(
        "--smooth-global-shifts",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--mask-central-cross",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--vertical-mask-size", type=int, default=1)
    parser.add_argument("--horizontal-mask-size", type=int, default=1)

    parser.add_argument("--gain", default=None, help="MRC/TIFF gain reference; multiplication convention")
    parser.add_argument("--dark", default=None, help="MRC/TIFF dark reference")
    parser.add_argument(
        "--replace-outliers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--mag-distortion-angle", type=float, default=0.0)
    parser.add_argument("--mag-distortion-major", type=float, default=1.0)
    parser.add_argument("--mag-distortion-minor", type=float, default=1.0)

    parser.add_argument(
        "--patch-correction",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--distortion-model",
        choices=("linear", "quadratic", "spline"),
        default="spline",
    )
    parser.add_argument("--patch-num-x", type=int, default=0)
    parser.add_argument("--patch-num-y", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=0)
    parser.add_argument(
        "--patch-plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write one PNG with smoothed patch boxes over the final corrected sum",
    )
    parser.add_argument(
        "--patch-plot-file",
        default=None,
        help=(
            "PNG path; default is OUTPUT_STEM_patch_displacement.png. In multi-input "
            "mode, use a directory or a template containing {stem}/{index}."
        ),
    )
    parser.add_argument(
        "--patch-plot-frame",
        type=int,
        default=0,
        help="1-based frame to display; 0 selects the final movie frame",
    )
    parser.add_argument(
        "--patch-plot-binning",
        type=int,
        default=8,
        help="Simple mean binning used only for the PNG background",
    )
    parser.add_argument("--patch-running-average", type=int, default=5)
    parser.add_argument("--patch-max-iterations", type=int, default=None)
    parser.add_argument(
        "--spline-residual-refine",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--spline-r1-iterations",
        type=int,
        default=50,
        help="LBFGS iterations for continuous CC-map spline refinement",
    )
    parser.add_argument(
        "--warp-mode",
        choices=("cistem", "inverse"),
        default="cistem",
        help="cistem reproduces Image::Distortion; inverse uses fixed-point grid sampling",
    )
    parser.add_argument(
        "--warp-domain",
        choices=("raw", "output"),
        default="raw",
        help="raw is more faithful; output uses less memory/time",
    )

    parser.add_argument(
        "--dose-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--restore-power",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--voltage",
        type=float,
        default=300.0,
        choices=(100.0, 200.0, 300.0),
    )
    parser.add_argument(
        "--exposure-per-frame", type=float, default=1.0,
        help="Dose in electrons/A^2 per processing frame; for EER this is per GROUPED frame",
    )
    parser.add_argument("--pre-exposure", type=float, default=0.0)
    parser.add_argument("--first-frame", type=int, default=1,
                        help="First frame in the final sum (1-based; grouped frame for EER)")
    parser.add_argument("--last-frame", type=int, default=0,
                        help="Last frame in the final sum; 0 means final frame (grouped frame for EER)")
    parser.add_argument(
        "--save-aligned-frames",
        default=None,
        metavar="OUTPUT_STACK.MRC_OR_DIRECTORY",
        help=(
            "Optional aligned-frame stack. In multi-input mode, use a directory "
            "or a template containing {stem}/{index}."
        ),
    )
    parser.add_argument("--deterministic", action="store_true")
    return parser


def run_single(args: argparse.Namespace) -> int:
    """Run one movie per process at a time, as in the v2 scheduler."""
    global _USE_CUDA_WARP
    _USE_CUDA_WARP = getattr(args, "cuda_warp", True)
    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = available_device(args.device)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    start_time = time.perf_counter()
    output_path = Path(args.output)
    output_dir = Path(args.output_dir) if args.output_dir else output_path.with_suffix("").with_name(output_path.stem + "_unbend")
    if args.write_log_files:
        output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Device: {device}")
    with MovieSource(
        args.input,
        device,
        gain_filename=args.gain,
        dark_filename=args.dark,
        replace_outliers=args.replace_outliers,
        magnification_angle=args.mag_distortion_angle,
        magnification_major=args.mag_distortion_major,
        magnification_minor=args.mag_distortion_minor,
        tiff_decoder=args.tiff_decoder,
        eer_grouping=args.eer_grouping,
        eer_upsampling=args.eer_upsampling,
        eer_remainder=args.eer_remainder,
        eer_cache=args.eer_cache,
        eer_gain_mode=args.eer_gain_mode,
    ) as movie:
        validate_arguments(args, movie.n_frames)
        output_height = round_nearest(movie.height / args.output_binning)
        output_width = round_nearest(movie.width / args.output_binning)
        x_bin = movie.width / output_width
        y_bin = movie.height / output_height
        average_bin = 0.5 * (x_bin + y_bin)
        rendered_pixel_size = args.pixel_size
        if movie.kind == "eer" and args.eer_pixel_size_mode == "physical":
            rendered_pixel_size /= movie.eer_upsampling
        output_pixel_size = rendered_pixel_size * average_bin
        # Preserve area-equivalent pixel size after anisotropic magnification correction.
        output_pixel_size /= math.sqrt(args.mag_distortion_major * args.mag_distortion_minor)
        termination = args.termination
        if termination is None:
            termination = 0.5 * output_pixel_size
        sg_window = 5 if args.exposure_per_frame <= 0 else odd_at_least(round_nearest(5.0 / args.exposure_per_frame), 3)

        log(f"Input: {movie.n_frames} frames, {movie.width}x{movie.height}")
        if movie.kind == "eer":
            log(f"EER pixel size (--eer-pixel-size-mode {args.eer_pixel_size_mode}): "
                f"physical {rendered_pixel_size * movie.eer_upsampling:g} A, "
                f"rendered {rendered_pixel_size:g} A")
            log(f"EER dose: {args.exposure_per_frame:g} e/A^2 per GROUPED processing frame; "
                "frame-selection options also use grouped indices")
        log(f"Output: {output_width}x{output_height}, pixel size {output_pixel_size:.6f} A")

        # unbend.cpp stores coeffspline_unitless_bfactor before the optional
        # final output-scale refinement.  Therefore the R1 CC maps use the
        # coarser pre-alignment pixel size, while patch alignment itself uses
        # output_pixel_size after final refinement.
        prebin_for_coeff = choose_prebin(output_pixel_size)
        pre_h_for_coeff = max(16, round_nearest(output_height / prebin_for_coeff))
        pre_w_for_coeff = max(16, round_nearest(output_width / prebin_for_coeff))
        actual_prebin_for_coeff = 0.5 * (output_height / pre_h_for_coeff + output_width / pre_w_for_coeff)
        coeffspline_unitless_bfactor = args.bfactor / ((output_pixel_size * actual_prebin_for_coeff) ** 2)
        log(f"R1 CC-map coarse unitless B-factor: {coeffspline_unitless_bfactor:.6g}")

        log("Preprocessing and Fourier binning")
        output_stack = build_output_stack(movie, output_height, output_width)

        # At native resolution, output_stack is the exact preprocessed raw
        # input. Global alignment mutates it, so retain a private copy only
        # if there is ample memory for the copy and FFT workspaces.
        raw_cache = None
        if (getattr(args, "reuse_frames", True) and movie.kind == "tiff" and device.type == "cuda"
                and args.patch_correction and args.warp_domain == "raw"
                and (output_height, output_width) == (movie.height, movie.width)):
            free, _ = torch.cuda.mem_get_info(device)
            workspace = max(2 << 30, 16 * output_stack[0].nbytes * min(movie.n_frames, args.align_batch))
            if free > 2 * output_stack.nbytes + workspace:
                try:
                    raw_cache = output_stack.clone()
                    log(f"Reusing preprocessed TIFF frames ({output_stack.nbytes / 2**30:.2f} GiB CUDA cache)")
                except torch.cuda.OutOfMemoryError:
                    log("TIFF frame cache unavailable, continuing in streaming mode")
            else:
                log("Limited free CUDA memory, streaming TIFF frames")

        log("Full-frame motion correction")
        globally_aligned, global_x, global_y = global_align(
            output_stack,
            output_pixel_size,
            args.minimum_shift,
            args.maximum_shift,
            termination,
            args.bfactor,
            args.max_iterations,
            args.running_average,
            sg_window,
            args.smooth_global_shifts,
            args.mask_central_cross,
            args.vertical_mask_size,
            args.horizontal_mask_size,
            batch_size=args.align_batch, need_aligned=not args.patch_correction,
        )

        del output_stack
        release_memory(device)

        local_model: Optional[MotionModel] = None
        centers: Optional[np.ndarray] = None
        patch_x: Optional[Tensor] = None
        patch_y: Optional[Tensor] = None
        bad_patches: Optional[Tensor] = None
        patch_grid_shape: Optional[Tuple[int, int]] = None
        patch_size: Optional[int] = None
        patch_source_stack: Optional[Tensor] = None
        if args.patch_correction:
            nx, ny, patch_size, centers = auto_patch_geometry(
                output_height,
                output_width,
                output_pixel_size,
                args.distortion_model,
                args.patch_num_x,
                args.patch_num_y,
                args.patch_size,
            )
            log(f"Patch geometry: {nx} x {ny}, patch box {patch_size} px")
            patch_grid_shape = (nx, ny)

            del globally_aligned
            # unbend.cpp forms the patch source from raw_image_stack after the
            # full-frame Fourier PhaseShift and then Fourier-resizes it to the
            # output/image_stack dimensions before ClipInto().  Build that stack
            # explicitly instead of clipping from the old output_stack-aligned copy.
            log("Building patch-source stack from raw frames after global Fourier shifts")
            patch_source_stack = build_patch_source_stack_from_raw(
                movie,
                output_height,
                output_width,
                global_x,
                global_y,
                raw_cache=raw_cache,
            )

            release_memory(device)

            local_model, patch_x, patch_y, bad_patches = fit_patch_motion_model(
                args.distortion_model,
                patch_source_stack,
                centers,
                patch_size,
                nx,
                ny,
                output_pixel_size,
                args.bfactor,
                args.maximum_shift,
                termination,
                args.patch_max_iterations or args.max_iterations,
                args.patch_running_average,
                args.exposure_per_frame,
                args.mask_central_cross,
                args.vertical_mask_size,
                args.horizontal_mask_size,
                args.spline_residual_refine,
                args.spline_r1_iterations,
                ccmap_unitless_bfactor=coeffspline_unitless_bfactor,
                batch_size=args.align_batch,
            )

        globally_aligned_for_final: Optional[Tensor]
        if local_model is not None:
            if args.warp_domain == "raw":
                globally_aligned_for_final = None
                if patch_source_stack is not None:
                    del patch_source_stack
                release_memory(device)
            else:
                globally_aligned_for_final = patch_source_stack
        else:
            globally_aligned_for_final = globally_aligned

        if args.write_log_files:
            save_motion_outputs(
                output_dir,
                args.input,
                output_pixel_size,
                global_x,
                global_y,
                centers,
                patch_x,
                patch_y,
                bad_patches,
                local_model,
                patch_grid_shape,
            )

        log("Applying final correction and forming sum")
        final_sum = final_sum_and_optional_frames(
            movie,
            globally_aligned_for_final,
            global_x,
            global_y,
            local_model,
            output_height,
            output_width,
            output_pixel_size,
            args.first_frame,
            args.last_frame,
            args.dose_filter,
            args.restore_power,
            args.voltage,
            args.exposure_per_frame,
            args.pre_exposure,
            args.warp_domain,
            args.warp_mode,
            args.save_aligned_frames,
            shifted_raw_cache=raw_cache,
        )
        del raw_cache
        final_sum_np = final_sum.detach().cpu().numpy()
        write_mrc_image(args.output, final_sum_np, output_pixel_size)

        if args.patch_plot:
            if local_model is not None and centers is not None and patch_size is not None:
                plot_frame_index = (
                    movie.n_frames - 1
                    if args.patch_plot_frame == 0
                    else args.patch_plot_frame - 1
                )
                patch_plot_path = (
                    Path(args.patch_plot_file)
                    if args.patch_plot_file
                    else output_path.with_name(output_path.stem + "_patch_displacement.png")
                )
                write_patch_displacement_png(
                    patch_plot_path,
                    final_sum_np,
                    centers,
                    patch_size,
                    local_model,
                    plot_frame_index,
                    display_binning=args.patch_plot_binning,
                )
                log(
                    f"Patch displacement PNG: {patch_plot_path} "
                    f"(frame {plot_frame_index + 1}, display bin {args.patch_plot_binning})"
                )
            else:
                log("Patch displacement PNG was not written because no local patch model exists")

    torch_sync(device)
    elapsed = time.perf_counter() - start_time
    log(f"Completed: {args.output}")
    if args.write_log_files:
        log(f"Shift/model/log files: {output_dir}")
    else:
        log("Shift/model/log files were not written (--write-log-files is off)")
    log(f"Elapsed: {elapsed:.2f} s")
    return 0



# ---------------------------------------------------------------------------
# Persistent multi-device batch scheduler
# ---------------------------------------------------------------------------


def _parse_gpu_ids(value: str) -> list[int]:
    """Parse comma-separated logical GPU IDs and compact inclusive ranges."""
    ids: list[int] = []
    for raw_token in value.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            if len(pieces) != 2:
                raise ValueError(f"Invalid GPU range {token!r}")
            first = int(pieces[0])
            last = int(pieces[1])
            if first < 0 or last < first:
                raise ValueError(f"Invalid GPU range {token!r}")
            ids.extend(range(first, last + 1))
        else:
            gpu_id = int(token)
            if gpu_id < 0:
                raise ValueError("GPU IDs must be non-negative")
            ids.append(gpu_id)
    if not ids:
        raise ValueError("No GPU IDs were supplied")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate GPU IDs are not allowed")
    return ids


def _expand_input_files(input_value: str) -> list[str]:
    """Expand one literal input path or one quoted glob in deterministic order."""
    expanded = os.path.expanduser(os.path.expandvars(input_value))
    if glob.has_magic(expanded):
        candidates = glob.glob(expanded, recursive=True)
    else:
        candidates = [expanded]

    paths: list[str] = []
    seen: set[str] = set()
    for candidate in sorted(candidates, key=lambda item: os.path.normcase(str(item))):
        path = Path(candidate)
        if not path.is_file():
            continue
        resolved = str(path.resolve())
        key = os.path.normcase(resolved)
        if key not in seen:
            seen.add(key)
            paths.append(resolved)
    if not paths:
        if glob.has_magic(expanded):
            raise FileNotFoundError(f"Input pattern matched no files: {input_value}")
        raise FileNotFoundError(f"Input file does not exist: {input_value}")
    return paths


def _normalize_device_string(value: str) -> str:
    try:
        device = torch.device(value.strip())
    except Exception as exc:
        raise ValueError(
            f"Invalid device string {value!r}. Use --device cuda:N for one GPU, "
            "or --gpu-ids/--devices for multiple GPUs."
        ) from exc
    if device.type == "cuda":
        index = 0 if device.index is None else int(device.index)
        if index < 0:
            raise ValueError(f"Invalid CUDA device index in {value!r}")
        return f"cuda:{index}"
    if device.type == "cpu":
        return "cpu"
    raise ValueError(f"Batch workers support CUDA or CPU devices, not {value!r}")


def _select_batch_devices(args: argparse.Namespace) -> list[str]:
    """Return logical worker devices before per-process CUDA isolation."""
    if args.gpu_ids is not None:
        if args.gpu_ids.strip().lower() == "all":
            count = int(torch.cuda.device_count())
            if count < 1:
                raise RuntimeError("--gpu-ids all requested, but no CUDA GPUs are visible")
            devices = [f"cuda:{index}" for index in range(count)]
        else:
            devices = [f"cuda:{index}" for index in _parse_gpu_ids(args.gpu_ids)]
    elif args.devices is not None:
        raw = [item.strip() for item in args.devices.split(",") if item.strip()]
        if not raw:
            raise ValueError("--devices requires at least one device")
        devices = [_normalize_device_string(item) for item in raw]
    else:
        requested = args.device.strip().lower()
        if requested == "auto":
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                devices = [f"cuda:{index}" for index in range(torch.cuda.device_count())]
            else:
                devices = ["cpu"]
        else:
            devices = [_normalize_device_string(requested)]

    cuda_devices = [item for item in devices if item.startswith("cuda:")]
    if cuda_devices:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA workers were requested, but torch.cuda.is_available() is False")
        visible = int(torch.cuda.device_count())
        seen: set[int] = set()
        for spec in cuda_devices:
            index = int(spec.split(":", 1)[1])
            if index >= visible:
                raise ValueError(
                    f"Requested {spec}, but only {visible} logical CUDA device(s) are visible. "
                    "GPU IDs are interpreted after CUDA_VISIBLE_DEVICES."
                )
            if index in seen:
                raise ValueError(f"Duplicate CUDA worker device: {spec}")
            seen.add(index)
    return devices


def _recognized_template(value: str) -> bool:
    return any(token in value for token in ("{stem}", "{name}", "{index}"))


def _format_task_template(value: str, task: dict[str, Any]) -> str:
    if not _recognized_template(value):
        return value
    try:
        return value.format(
            stem=task["stem"],
            name=Path(task["input"]).name,
            index=int(task["index"]) + 1,
        )
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"Invalid batch path template {value!r}: {exc}") from exc


def _resolve_batch_file_option(
    value: Optional[str],
    task: dict[str, Any],
    total_tasks: int,
    default_filename: str,
    expected_suffixes: tuple[str, ...],
    option_name: str,
) -> Optional[str]:
    """Resolve a per-task optional file path without allowing worker collisions."""
    if value is None:
        return None
    if _recognized_template(value):
        return str(Path(_format_task_template(value, task)))

    path = Path(value)
    suffix = path.suffix.lower()
    if total_tasks == 1 and suffix in expected_suffixes:
        return str(path)
    if path.is_dir() or suffix == "":
        return str(path / default_filename)
    raise ValueError(
        f"{option_name}={value!r} would be shared by multiple inputs. Use a directory "
        "or include {stem} or {index} in the path."
    )


def _build_batch_tasks(args: argparse.Namespace, input_files: Sequence[str]) -> list[dict[str, Any]]:
    """Create collision-free per-movie paths for an input glob/batch."""
    output_root = Path(os.path.expanduser(os.path.expandvars(args.output)))
    if output_root.exists() and not output_root.is_dir():
        raise ValueError(f"Batch OUTPUT must be a directory, but this is a file: {output_root}")
    if not output_root.exists() and output_root.suffix.lower() in {".mrc", ".mrcs"}:
        raise ValueError(
            "A glob or multi-device run requires OUTPUT to be a directory, not an MRC filename"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    suffix = str(args.output_suffix)
    if not suffix:
        raise ValueError("--output-suffix must not be empty")
    if Path(suffix).name != suffix or "/" in suffix or "\\" in suffix:
        raise ValueError("--output-suffix must be a filename suffix, not a path")

    tasks: list[dict[str, Any]] = []
    total = len(input_files)
    for index, input_file in enumerate(input_files):
        stem = Path(input_file).stem
        task: dict[str, Any] = {
            "index": index,
            "input": str(input_file),
            "stem": stem,
            "output": str(output_root / f"{stem}{suffix}"),
        }

        if args.output_dir is not None:
            if _recognized_template(args.output_dir):
                log_dir = _format_task_template(args.output_dir, task)
            else:
                log_dir = str(Path(args.output_dir) / f"{stem}_unbend")
        else:
            log_dir = str((output_root / f"{stem}_unbend"))
        task["output_dir"] = log_dir

        task["patch_plot_file"] = _resolve_batch_file_option(
            args.patch_plot_file,
            task,
            total,
            f"{stem}{suffix.rsplit('.', 1)[0] if '.' in suffix else suffix}_patch_displacement.png",
            (".png",),
            "--patch-plot-file",
        )
        task["save_aligned_frames"] = _resolve_batch_file_option(
            args.save_aligned_frames,
            task,
            total,
            f"{stem}_aligned_frames.mrc",
            (".mrc", ".mrcs"),
            "--save-aligned-frames",
        )
        tasks.append(task)

    generated: dict[str, tuple[str, str]] = {}
    for task in tasks:
        candidates: list[tuple[str, Optional[str]]] = [("output", task["output"])]
        if args.write_log_files:
            candidates.append(("log directory", task["output_dir"]))
        if task["patch_plot_file"] is not None:
            candidates.append(("patch plot", task["patch_plot_file"]))
        if task["save_aligned_frames"] is not None:
            candidates.append(("aligned frames", task["save_aligned_frames"]))
        for kind, candidate in candidates:
            if candidate is None:
                continue
            key = os.path.normcase(str(Path(candidate).absolute()))
            previous = generated.get(key)
            if previous is not None:
                prev_kind, prev_input = previous
                raise RuntimeError(
                    f"Batch output collision at {candidate}: {kind} for {task['input']} "
                    f"conflicts with {prev_kind} for {prev_input}. Inputs with identical "
                    "basenames need separate runs or renamed files."
                )
            generated[key] = (kind, task["input"])
    return tasks


def _existing_output_is_complete_enough(filename: str) -> bool:
    try:
        return Path(filename).is_file() and Path(filename).stat().st_size > 1024
    except OSError:
        return False


def _task_namespace(
    base_values: dict[str, Any],
    task: dict[str, Any],
    runtime_device: str,
    cpu_threads: int,
) -> argparse.Namespace:
    values = dict(base_values)
    values.update(
        input=task["input"],
        output=task["output"],
        output_dir=task["output_dir"],
        patch_plot_file=task["patch_plot_file"],
        save_aligned_frames=task["save_aligned_frames"],
        device=runtime_device,
        devices=None,
        gpu_ids=None,
        cpu_threads=int(cpu_threads),
        last_frame=int(base_values.get("last_frame", 0)),
    )
    return argparse.Namespace(**values)


def _automatic_worker_threads(args: argparse.Namespace, worker_count: int) -> int:
    if args.worker_cpu_threads < 0:
        raise ValueError("--worker-cpu-threads must be >= 0")
    if args.worker_cpu_threads > 0:
        return int(args.worker_cpu_threads)
    logical_cpus = max(1, int(os.cpu_count() or 1))
    per_worker_budget = max(1, logical_cpus // max(1, worker_count))
    return max(1, min(int(args.cpu_threads), 4, per_worker_budget))


def _worker_specs(logical_devices: Sequence[str]) -> list[dict[str, Any]]:
    """Map logical CUDA IDs to one-device CUDA_VISIBLE_DEVICES child environments."""
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    inherited_tokens: Optional[list[str]] = None
    if inherited is not None and inherited.strip() not in {"", "-1"}:
        inherited_tokens = [token.strip() for token in inherited.split(",") if token.strip()]

    counts: dict[str, int] = {}
    for logical_label in logical_devices:
        counts[str(logical_label)] = counts.get(str(logical_label), 0) + 1

    specs: list[dict[str, Any]] = []
    for worker_index, logical_label_value in enumerate(logical_devices):
        logical_label = str(logical_label_value)
        display_label = (
            logical_label
            if counts[logical_label] == 1
            else f"{logical_label}/w{worker_index}"
        )
        device = torch.device(logical_label)
        if device.type == "cuda":
            logical_index = 0 if device.index is None else int(device.index)
            if inherited_tokens is not None:
                if logical_index >= len(inherited_tokens):
                    raise ValueError(
                        f"Logical {logical_label} is outside CUDA_VISIBLE_DEVICES={inherited!r}"
                    )
                child_visible = inherited_tokens[logical_index]
            else:
                child_visible = str(logical_index)
            runtime_device = "cuda:0"
        else:
            child_visible = ""
            runtime_device = "cpu"
        specs.append(
            {
                "worker_index": worker_index,
                "label": display_label,
                "logical_label": logical_label,
                "cuda_visible_devices": child_visible,
                "runtime_device": runtime_device,
            }
        )
    return specs


def _persistent_worker_loop(
    spec: dict[str, Any],
    base_values: dict[str, Any],
    task_queue: Any,
    result_queue: Any,
    cpu_threads: int,
) -> None:
    """One long-lived process, isolated to one GPU, processing complete stacks."""
    worker_index = int(spec["worker_index"])
    label = str(spec["label"])
    runtime_device = str(spec["runtime_device"])
    try:
        torch.set_num_threads(max(1, int(cpu_threads)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        device = available_device(runtime_device)
        if device.type == "cuda":
            torch.cuda.set_device(0)
            # Force CUDA runtime/context initialization before the parent starts
            # the next worker. This keeps both Python/PyTorch import and CUDA
            # shared-library loading serialized on NFS installations.
            probe = torch.empty(1, dtype=torch.float32, device=device)
            del probe
            torch.cuda.synchronize(device)
            device_name = torch.cuda.get_device_name(device)
        else:
            device_name = "CPU"
        result_queue.put(
            {
                "kind": "ready",
                "worker_index": worker_index,
                "label": label,
                "pid": os.getpid(),
                "device_name": device_name,
            }
        )
    except BaseException as exc:
        result_queue.put(
            {
                "kind": "fatal",
                "worker_index": worker_index,
                "label": label,
                "pid": os.getpid(),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        return

    while True:
        task = task_queue.get()
        if task is None:
            break
        started = time.perf_counter()
        set_log_prefix(f"[{label} | {task['stem']}] ")
        try:
            task_args = _task_namespace(base_values, task, runtime_device, cpu_threads)
            return_code = run_single(task_args)
            if return_code != 0:
                raise RuntimeError(f"run_single returned exit status {return_code}")
            elapsed = time.perf_counter() - started
            result_queue.put(
                {
                    "kind": "done",
                    "worker_index": worker_index,
                    "label": label,
                    "task_index": int(task["index"]),
                    "input": task["input"],
                    "output": task["output"],
                    "elapsed_s": float(elapsed),
                }
            )
        except BaseException as exc:
            error_traceback = traceback.format_exc()
            gc.collect()
            if runtime_device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            result_queue.put(
                {
                    "kind": "error",
                    "worker_index": worker_index,
                    "label": label,
                    "task_index": int(task["index"]),
                    "input": task["input"],
                    "output": task["output"],
                    "elapsed_s": float(time.perf_counter() - started),
                    "error": str(exc),
                    "traceback": error_traceback,
                }
            )
        finally:
            set_log_prefix("")
            gc.collect()
            if runtime_device.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    result_queue.put(
        {
            "kind": "stopped",
            "worker_index": worker_index,
            "label": label,
            "pid": os.getpid(),
        }
    )


def _restore_environment(name: str, existed: bool, value: Optional[str]) -> None:
    if existed:
        assert value is not None
        os.environ[name] = value
    else:
        os.environ.pop(name, None)


def _start_bound_worker(
    context: Any,
    spec: dict[str, Any],
    base_values: dict[str, Any],
    task_queue: Any,
    result_queue: Any,
    cpu_threads: int,
) -> mp.Process:
    """Spawn one child with GPU binding and thread limits set before imports."""
    process = context.Process(
        target=_persistent_worker_loop,
        args=(spec, base_values, task_queue, result_queue, cpu_threads),
        name=f"unbend-{str(spec['label']).replace(':', '-').replace('/', '-')}",
    )

    temporary_environment = {
        "CUDA_VISIBLE_DEVICES": str(spec["cuda_visible_devices"]),
        "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        "OMP_NUM_THREADS": str(cpu_threads),
        "MKL_NUM_THREADS": str(cpu_threads),
        "OPENBLAS_NUM_THREADS": str(cpu_threads),
        "NUMEXPR_NUM_THREADS": str(cpu_threads),
    }
    previous: dict[str, tuple[bool, Optional[str]]] = {}
    for name, value in temporary_environment.items():
        previous[name] = (name in os.environ, os.environ.get(name))
        os.environ[name] = value
    try:
        process.start()
    finally:
        for name, (existed, value) in previous.items():
            _restore_environment(name, existed, value)
    return process


def _wait_for_serial_worker_ready(
    process: mp.Process,
    expected_spec: dict[str, Any],
    result_queue: Any,
    startup_started: float,
) -> dict[str, Any]:
    expected_index = int(expected_spec["worker_index"])
    while True:
        try:
            message = result_queue.get(timeout=1.0)
        except queue.Empty:
            if not process.is_alive() and process.exitcode is not None:
                raise RuntimeError(
                    f"Worker {expected_index} ({expected_spec['label']}) exited with "
                    f"code {process.exitcode} while importing/initializing PyTorch"
                )
            continue
        kind = message.get("kind")
        worker_index = int(message.get("worker_index", -1))
        if worker_index != expected_index:
            raise RuntimeError(
                f"Unexpected startup message from worker {worker_index} while waiting "
                f"for worker {expected_index}: {message!r}"
            )
        if kind == "ready":
            elapsed = time.perf_counter() - startup_started
            print(
                f"Worker {worker_index} ready on {message['label']} "
                f"({message['device_name']}, PID {message['pid']}); serialized "
                f"spawn/import/CUDA init {elapsed:.2f} s",
                flush=True,
            )
            return message
        if kind == "fatal":
            raise RuntimeError(
                f"Worker {worker_index} ({message['label']}) failed during startup:\n"
                f"{message['traceback']}"
            )
        raise RuntimeError(f"Unexpected worker startup message: {message!r}")


def _terminate_workers(processes: Sequence[mp.Process]) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=5.0)


def _run_batch_single_device(
    args: argparse.Namespace,
    tasks: Sequence[dict[str, Any]],
    device_spec: str,
    cpu_threads: int,
) -> int:
    """Persistent one-process batch path when only one device is selected."""
    print(
        f"Batch mode: one persistent process on {device_spec}; {len(tasks)} movie stack(s)",
        flush=True,
    )
    base_values = dict(vars(args))
    failures: list[dict[str, Any]] = []
    completed = 0
    for task in tasks:
        set_log_prefix(f"[{device_spec} | {task['stem']}] ")
        started = time.perf_counter()
        try:
            task_args = _task_namespace(base_values, task, device_spec, cpu_threads)
            run_single(task_args)
            elapsed = time.perf_counter() - started
            completed += 1
            if args.progress_every > 0 and (
                completed % args.progress_every == 0 or completed == len(tasks)
            ):
                print(
                    f"Batch progress: {completed}/{len(tasks)} completed; "
                    f"latest {Path(task['input']).name} on {device_spec} in {elapsed:.2f} s",
                    flush=True,
                )
        except BaseException as exc:
            failure = {
                "input": task["input"],
                "output": task["output"],
                "device": device_spec,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            if not args.continue_on_error:
                raise
            print(
                f"ERROR: {task['input']} failed on {device_spec}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            set_log_prefix("")
            gc.collect()
            if device_spec.startswith("cuda"):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    print(
        f"Batch completed: {completed} succeeded, {len(failures)} failed",
        flush=True,
    )
    return 1 if failures else 0


def _run_batch_multi_device(
    args: argparse.Namespace,
    tasks: Sequence[dict[str, Any]],
    logical_devices: Sequence[str],
    cpu_threads: int,
) -> int:
    """Run a dynamic one-complete-stack-per-GPU persistent worker queue."""
    worker_count = min(len(logical_devices), len(tasks))
    selected_devices = list(logical_devices[:worker_count])
    specs = _worker_specs(selected_devices)
    print(
        f"Multi-GPU batch mode: {worker_count} persistent worker(s), one complete "
        "movie stack per worker at a time",
        flush=True,
    )
    print("Worker devices: " + ", ".join(selected_devices), flush=True)
    print(
        "Worker startup is serialized: each child finishes Python/PyTorch import "
        "and CUDA initialization before the next child is spawned.",
        flush=True,
    )
    print(f"Per-worker CPU threads: {cpu_threads}", flush=True)

    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()
    processes: list[mp.Process] = []
    base_values = dict(vars(args))

    try:
        for spec in specs:
            startup_started = time.perf_counter()
            process = _start_bound_worker(
                context,
                spec,
                base_values,
                task_queue,
                result_queue,
                cpu_threads,
            )
            processes.append(process)
            _wait_for_serial_worker_ready(process, spec, result_queue, startup_started)

        for task in tasks:
            task_queue.put(task)
        for _ in processes:
            task_queue.put(None)

        terminal = 0
        succeeded = 0
        failures: list[dict[str, Any]] = []
        worker_labels = [str(spec["label"]) for spec in specs]
        per_device: dict[str, dict[str, float | int]] = {
            label: {"completed": 0, "busy_s": 0.0} for label in worker_labels
        }
        while terminal < len(tasks):
            try:
                message = result_queue.get(timeout=1.0)
            except queue.Empty:
                dead = [
                    process
                    for process in processes
                    if not process.is_alive() and process.exitcode is not None
                ]
                if dead and all(not process.is_alive() for process in processes):
                    details = ", ".join(
                        f"{process.name}: exit {process.exitcode}" for process in dead
                    )
                    raise RuntimeError(
                        "All workers exited before every movie reached a terminal state: "
                        + details
                    )
                continue

            kind = message.get("kind")
            if kind == "stopped":
                continue
            if kind not in {"done", "error"}:
                raise RuntimeError(f"Unexpected worker result message: {message!r}")

            terminal += 1
            label = str(message["label"])
            elapsed = float(message.get("elapsed_s", 0.0))
            per_device[label]["busy_s"] = float(per_device[label]["busy_s"]) + elapsed
            if kind == "done":
                succeeded += 1
                per_device[label]["completed"] = int(per_device[label]["completed"]) + 1
                if args.progress_every > 0 and (
                    terminal % args.progress_every == 0 or terminal == len(tasks)
                ):
                    print(
                        f"Batch progress: {terminal}/{len(tasks)} terminal, "
                        f"{succeeded} succeeded; latest {Path(message['input']).name} "
                        f"on {label} in {elapsed:.2f} s",
                        flush=True,
                    )
            else:
                failures.append(message)
                print(
                    f"ERROR: {message['input']} failed on {label}: {message['error']}",
                    file=sys.stderr,
                    flush=True,
                )
                if not args.continue_on_error:
                    raise RuntimeError(
                        f"Movie failed on {label}: {message['input']}\n"
                        f"{message['traceback']}"
                    )

        for process in processes:
            process.join(timeout=30.0)
        lingering = [process for process in processes if process.is_alive()]
        if lingering:
            _terminate_workers(lingering)

        print(
            f"Batch completed: {succeeded} succeeded, {len(failures)} failed",
            flush=True,
        )
        for label in worker_labels:
            entry = per_device[label]
            print(
                f"  {label}: {int(entry['completed'])} completed, "
                f"{float(entry['busy_s']):.2f} s summed busy time",
                flush=True,
            )
        return 1 if failures else 0
    except BaseException:
        _terminate_workers(processes)
        raise
    finally:
        # Fail-fast termination can leave queued tasks without readers. Do not
        # wait for feeder threads in that case, or an NFS/worker failure could
        # turn into a parent-process shutdown hang.
        try:
            task_queue.cancel_join_thread()
            task_queue.close()
        except Exception:
            pass
        try:
            result_queue.cancel_join_thread()
            result_queue.close()
        except Exception:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.progress_every < 0:
        parser.error("--progress-every must be >= 0")
    if args.worker_cpu_threads < 0:
        parser.error("--worker-cpu-threads must be >= 0")

    input_files = _expand_input_files(args.input)
    input_is_glob = glob.has_magic(os.path.expanduser(os.path.expandvars(args.input)))
    explicit_multi = args.gpu_ids is not None or args.devices is not None
    batch_mode = input_is_glob or len(input_files) > 1 or explicit_multi

    if not batch_mode:
        args.input = input_files[0]
        if args.skip_existing and _existing_output_is_complete_enough(args.output):
            print(f"Skipping existing output: {args.output}", flush=True)
            return 0
        set_log_prefix("")
        return run_single(args)

    print(f"Batch input matched {len(input_files)} movie stack(s)", flush=True)
    tasks = _build_batch_tasks(args, input_files)
    if args.skip_existing:
        pending: list[dict[str, Any]] = []
        for task in tasks:
            if _existing_output_is_complete_enough(task["output"]):
                print(f"Skipping existing output: {task['output']}", flush=True)
            else:
                pending.append(task)
        tasks = pending
    if not tasks:
        print("No pending movie stacks remain", flush=True)
        return 0

    devices = _select_batch_devices(args)
    if not devices:
        raise RuntimeError("No processing devices were selected")
    devices = devices[: min(len(devices), len(tasks))]
    cpu_threads = _automatic_worker_threads(args, len(devices))

    if len(devices) == 1:
        return _run_batch_single_device(args, tasks, devices[0], cpu_threads)
    return _run_batch_multi_device(args, tasks, devices, cpu_threads)


if __name__ == "__main__":
    mp.freeze_support()
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Interrupted")
        raise SystemExit(130)
    except Exception as exc:
        log(f"ERROR: {exc}")
        raise
