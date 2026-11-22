'''https://github.com/rjgpinel/RLBench/blob/ebdc3392c1a11c4cdcc9a440cd61ec345bef42ec/rlbench/backend/utils.py#L220
'''
import numpy as np
from PIL import Image

def _resize_if_needed(image, size):
    if image.size[0] != size[0] or image.size[1] != size[1]:
        image = image.resize(size)
    return image

def rgb_handles_to_mask(rgb_coded_handles):
  """Decode an RGB-coded PyRep handle map to the uint16 dataset contract."""
  rgb = np.asarray(rgb_coded_handles)
  if np.issubdtype(rgb.dtype, np.floating):
    scale = 255.0 if rgb.size and float(rgb.max()) <= 1.0 else 1.0
    rgb = np.rint(rgb * scale)
  rgb = rgb.astype(np.uint32)
  handles = rgb[:, :, 0] + (rgb[:, :, 1] << 8) + (rgb[:, :, 2] << 16)
  handles[handles == 0xFFFFFF] = 0
  if handles.size and int(handles.max()) > np.iinfo(np.uint16).max:
    raise ValueError("RLBench object handle exceeds the uint16 mask contract.")
  return handles.astype(np.uint16)


def load_mask_image(image_file):
    # image_size: (width, height)
    sem_mask = rgb_handles_to_mask(
        np.array(
            Image.open(image_file)
        ) / 255.0
    )

    return sem_mask
