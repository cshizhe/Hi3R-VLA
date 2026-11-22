"""LeRobot-v3-compatible 12-bit depth quantization and HEVC video I/O.

The format and defaults follow Hugging Face LeRobot's Apache-2.0 licensed
``configs.video``, ``datasets.depth_utils``, and ``datasets.video_utils``. This
backport lets the repository keep LeRobot 0.3.x installed while sharing one
depth contract across dataset converters and Hi3R-VLA readers.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import av
import numpy as np
from numpy.typing import NDArray


DEPTH_QMAX = (1 << 12) - 1
MM_PER_METRE = 1000.0

# x265 threading of the depth encoder. x265 sizes its pools to the host node when left alone
# (80-192 threads per process on Jean Zay), so the pools follow the ALLOCATION instead: one pool
# thread and one frame thread per allocated core, capped. `frame-threads` is the lever -- a
# 256x256 frame is four CTU rows, so WPP alone gives 1.4x while frame parallelism gives 4.3x, and
# lossless HEVC decodes to the same 12-bit codes whatever the thread split (measured: 2.33x on a
# whole conversion, outputs compared frame by frame). Readers pass the params recorded in meta/info.json and never
# use them to decode, so datasets written before and after this default stay interchangeable.
DEPTH_ENCODE_THREADS_ENV = ("HI3R_VLA_DEPTH_ENCODE_THREADS", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS")
DEPTH_ENCODE_MAX_THREADS = 8
DEPTH_ENCODE_BASE_PARAMS = "lossless=1:log-level=none"


def depth_encode_threads() -> int:
    """Threads the depth encoder may use: the allocation, capped, 1 when nothing says otherwise."""

    for name in DEPTH_ENCODE_THREADS_ENV:
        value = os.environ.get(name, "").strip()
        if not value:
            continue
        try:
            threads = int(value)
        except ValueError:
            continue
        if threads >= 1:
            return min(threads, DEPTH_ENCODE_MAX_THREADS)
    return 1


def default_x265_params() -> str:
    """Lossless HEVC with the pools bound to the allocation (see DEPTH_ENCODE_THREADS_ENV)."""

    threads = depth_encode_threads()
    params = f"{DEPTH_ENCODE_BASE_PARAMS}:pools={threads}:frame-threads={threads}"
    return params if threads == 1 else f"{params}:wpp=1"


@dataclass(frozen=True)
class DepthEncoding:
    """Persisted LeRobot v3 depth quantizer and video encoder settings."""

    depth_min: float = 0.01
    depth_max: float = 10.0
    shift: float = 3.5
    use_log: bool = True
    pix_fmt: str = "gray12le"
    codec: str = "hevc"
    encoder: str = "libx265"
    video_backend: str = "pyav"
    g: int = 2
    crf: int = 30
    fast_decode: int = 0
    # Bounded pools sized to the allocation, one thread when nothing says otherwise.
    x265_params: str = field(default_factory=default_x265_params)
    quantization_bits: int = 12

    def validate(self) -> None:
        """Validate the subset of LeRobot depth settings supported here."""

        if not math.isfinite(self.depth_min) or not math.isfinite(self.depth_max):
            raise ValueError("Depth bounds must be finite.")
        if self.depth_max <= self.depth_min:
            raise ValueError("depth_max must be greater than depth_min.")
        if self.use_log and self.depth_min + self.shift <= 0:
            raise ValueError("depth_min + shift must be positive in log mode.")
        if self.quantization_bits != 12:
            raise ValueError("Only LeRobot's 12-bit depth format is supported.")
        if self.pix_fmt != "gray12le":
            raise ValueError("Only LeRobot's gray12le depth pixel format is supported.")
        if self.video_backend != "pyav":
            raise ValueError("Only LeRobot's PyAV depth backend is supported.")
        if self.g <= 0:
            raise ValueError("g must be positive.")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible complete codec configuration."""

        self.validate()
        return asdict(self)

    def feature_info(self, *, depth_unit: Literal["m", "mm"] = "m") -> dict[str, object]:
        """Return LeRobot v3 video-feature metadata for this encoding."""

        if depth_unit not in ("m", "mm"):
            raise ValueError(f"Unsupported depth unit: {depth_unit!r}.")
        self.validate()
        return {
            "video.codec": self.codec,
            "video.pix_fmt": self.pix_fmt,
            "video.video_backend": self.video_backend,
            "video.extra_options": {"x265-params": self.x265_params},
            "video.g": self.g,
            "video.crf": self.crf,
            "video.fast_decode": self.fast_decode,
            "video.depth_min": self.depth_min,
            "video.depth_max": self.depth_max,
            "video.shift": self.shift,
            "video.use_log": self.use_log,
            "is_depth_map": True,
            "depth_unit": depth_unit,
            "has_audio": False,
        }


def _squeeze_depth_channel(depth: NDArray) -> NDArray:
    array = np.asarray(depth)
    if array.ndim >= 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim >= 3 and array.shape[-3] == 1:
        array = np.squeeze(array, axis=-3)
    return array


def _as_depth_stack(depth: NDArray) -> NDArray:
    array = _squeeze_depth_channel(depth)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3:
        raise ValueError(
            "Depth must have shape [H,W], [T,H,W], [T,H,W,1], or "
            f"[T,1,H,W]; got {array.shape}."
        )
    return array


def quantize_depth(
    depth: NDArray,
    encoding: DepthEncoding,
    *,
    input_unit: Literal["auto", "m", "mm"] = "auto",
) -> NDArray[np.uint16]:
    """Quantize depth into LeRobot's uint16-carried 12-bit codes."""

    encoding.validate()
    if input_unit not in ("auto", "m", "mm"):
        raise ValueError(f"Unsupported input_unit: {input_unit!r}.")
    array = _as_depth_stack(np.asarray(depth))
    if not np.all(np.isfinite(array)):
        raise ValueError("Depth contains non-finite values.")
    resolved_unit = (
        "m"
        if input_unit == "auto" and np.issubdtype(array.dtype, np.floating)
        else "mm"
        if input_unit == "auto"
        else input_unit
    )
    depth_f = array.astype(np.float32, copy=False)
    unit_scale = 1.0 if resolved_unit == "m" else MM_PER_METRE
    depth_min = np.float32(encoding.depth_min * unit_scale)
    depth_max = np.float32(encoding.depth_max * unit_scale)
    shift = np.float32(encoding.shift * unit_scale)

    if encoding.use_log:
        log_min = math.log(float(depth_min + shift))
        log_max = math.log(float(depth_max + shift))
        norm = (np.log(depth_f + shift) - log_min) / (log_max - log_min)
    else:
        norm = (depth_f - depth_min) / (depth_max - depth_min)
    return np.rint(norm * DEPTH_QMAX).clip(0, DEPTH_QMAX).astype(
        np.uint16, copy=False
    )


def dequantize_depth(
    quantized: NDArray[np.integer],
    encoding: DepthEncoding,
    *,
    output_unit: Literal["m", "mm"] = "m",
) -> NDArray[np.float32] | NDArray[np.uint16]:
    """Invert LeRobot depth quantization into metres or uint16 millimetres."""

    encoding.validate()
    if output_unit not in ("m", "mm"):
        raise ValueError(f"Unsupported output_unit: {output_unit!r}.")
    codes = np.asarray(quantized)
    if np.any(codes < 0) or np.any(codes > DEPTH_QMAX):
        raise ValueError(f"Depth codes must be in [0, {DEPTH_QMAX}].")

    norm = codes.astype(np.float32) / np.float32(DEPTH_QMAX)
    if encoding.use_log:
        log_min = math.log(encoding.depth_min + encoding.shift)
        log_max = math.log(encoding.depth_max + encoding.shift)
        depth_m = np.exp(norm * (log_max - log_min) + log_min)
        depth_m -= encoding.shift
    else:
        depth_m = norm * (encoding.depth_max - encoding.depth_min)
        depth_m += encoding.depth_min
    depth_m = np.clip(depth_m, encoding.depth_min, encoding.depth_max)
    if output_unit == "m":
        return depth_m.astype(np.float32, copy=False)
    return np.rint(depth_m * MM_PER_METRE).clip(0, 65535).astype(
        np.uint16, copy=False
    )


def _write_u16_plane(plane: av.video.plane.VideoPlane, source: NDArray[np.uint16]) -> None:
    """Copy an unpadded uint16 image into a possibly padded PyAV plane."""

    height, width = source.shape
    stride = plane.line_size // np.dtype(np.uint16).itemsize
    destination = np.frombuffer(plane, dtype=np.uint16).reshape(height, stride)
    destination.fill(0)
    destination[:, :width] = source


def encode_depth_video(
    depth: NDArray,
    output_path: str | Path,
    *,
    fps: int,
    encoding: DepthEncoding | None = None,
    input_unit: Literal["auto", "m", "mm"] = "auto",
) -> NDArray[np.uint16]:
    """Encode one depth sequence using LeRobot v3's PyAV HEVC path."""

    if fps <= 0:
        raise ValueError("fps must be positive.")
    encoding = DepthEncoding() if encoding is None else encoding
    encoding.validate()
    quantized = np.ascontiguousarray(
        quantize_depth(depth, encoding, input_unit=input_unit)
    )
    num_frames, height, width = quantized.shape
    if num_frames == 0:
        raise ValueError("Cannot encode an empty depth video.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    options = {
        "g": str(encoding.g),
        "crf": str(encoding.crf),
        "x265-params": encoding.x265_params,
    }
    libav_logger = logging.getLogger("libav")
    previous_log_level = libav_logger.level
    previous_av_log_level = av.logging.get_level()
    libav_logger.setLevel(av.logging.WARNING)
    # Keep FFmpeg/x265 diagnostics out of stdout/stderr during batch encoding.
    # Restore PyAV's previous callback state instead of its terminal callback.
    av.logging.set_level(av.logging.PANIC)
    try:
        with av.open(
            str(output_path),
            mode="w",
            options={"movflags": "faststart"},
        ) as container:
            stream = container.add_stream(encoding.encoder, fps, options=options)
            stream.pix_fmt = encoding.pix_fmt
            stream.width = width
            stream.height = height
            for codes in quantized:
                frame = av.VideoFrame.from_ndarray(codes, format=encoding.pix_fmt)
                _write_u16_plane(frame.planes[0], codes)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    finally:
        libav_logger.setLevel(previous_log_level)
        av.logging.set_level(previous_av_log_level)
    if not output_path.is_file():
        raise RuntimeError(f"Depth video was not created: {output_path}")
    return quantized


def decode_quantized_depth_frames(
    video_path: str | Path,
    *,
    frame_indices: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
) -> NDArray[np.uint16]:
    """Selectively decode exact 12-bit codes using LeRobot's PyAV seek path.

    ``frame_indices=None`` decodes the full video. Requested order and duplicate
    indices are preserved when a subset is supplied.
    """

    requested = None if frame_indices is None else [int(index) for index in frame_indices]
    if requested is not None:
        if not requested:
            raise ValueError("frame_indices cannot be empty.")
        if min(requested) < 0:
            raise IndexError("frame_indices must be non-negative.")

    decoded: dict[int, NDArray[np.uint16]] = {}
    with av.open(str(video_path), mode="r") as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        if requested is not None:
            first_index = min(requested)
            first_timestamp = first_index / fps
            seek_offset = max(0, round(first_timestamp / float(stream.time_base)) - 1)
            container.seek(
                seek_offset,
                backward=True,
                any_frame=False,
                stream=stream,
            )
            last_index = max(requested)
        else:
            last_index = None

        requested_set = set(requested or [])
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_index = round(float(frame.pts * stream.time_base) * fps)
            codes = frame.to_ndarray(format="gray12le").astype(
                np.uint16, copy=False
            )
            if requested is None:
                decoded[frame_index] = codes
            elif frame_index in requested_set:
                decoded[frame_index] = codes
            if last_index is not None and frame_index >= last_index:
                break

    if requested is None:
        if not decoded:
            raise RuntimeError(f"No depth frames decoded from {video_path}.")
        decoded_indices = sorted(decoded)
        expected_indices = list(range(decoded_indices[-1] + 1))
        if decoded_indices != expected_indices:
            raise RuntimeError(
                f"Non-contiguous depth frame indices in {video_path}: "
                f"{decoded_indices}."
            )
        return np.stack([decoded[index] for index in decoded_indices])
    missing = sorted(set(requested) - set(decoded))
    if missing:
        raise IndexError(f"Depth frame indices not found in {video_path}: {missing}")
    return np.stack([decoded[index] for index in requested])


def decode_depth_frames(
    video_path: str | Path,
    *,
    frame_indices: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    encoding: DepthEncoding | None = None,
    output_unit: Literal["m", "mm"] = "m",
) -> NDArray[np.float32] | NDArray[np.uint16]:
    """Decode selected frames and invert LeRobot depth quantization."""

    encoding = DepthEncoding() if encoding is None else encoding
    codes = decode_quantized_depth_frames(video_path, frame_indices=frame_indices)
    return dequantize_depth(codes, encoding, output_unit=output_unit)


def decode_depth_frame(
    video_path: str | Path,
    frame_index: int,
    *,
    encoding: DepthEncoding | None = None,
    output_unit: Literal["m", "mm"] = "m",
) -> NDArray[np.float32] | NDArray[np.uint16]:
    """Decode one frame without materializing the full episode."""

    return decode_depth_frames(
        video_path,
        frame_indices=[frame_index],
        encoding=encoding,
        output_unit=output_unit,
    )[0]


def decode_depth_video(
    video_path: str | Path,
    *,
    encoding: DepthEncoding | None = None,
    output_unit: Literal["m", "mm"] = "m",
) -> NDArray[np.float32] | NDArray[np.uint16]:
    """Decode all frames; prefer :func:`decode_depth_frame` for sparse reads."""

    return decode_depth_frames(
        video_path,
        encoding=encoding,
        output_unit=output_unit,
    )
