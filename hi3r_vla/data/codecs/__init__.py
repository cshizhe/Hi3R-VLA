"""Dataset storage codecs shared by Hi3R-VLA preparation and readers."""

from .depth_video import (
    DEPTH_QMAX,
    DepthEncoding,
    decode_depth_frame,
    decode_depth_frames,
    decode_depth_video,
    decode_quantized_depth_frames,
    dequantize_depth,
    encode_depth_video,
    quantize_depth,
)

__all__ = [
    "DEPTH_QMAX",
    "DepthEncoding",
    "decode_depth_frame",
    "decode_depth_frames",
    "decode_depth_video",
    "decode_quantized_depth_frames",
    "dequantize_depth",
    "encode_depth_video",
    "quantize_depth",
]
