"""RLBench depth-image decoding.

Extracted from https://github.com/rjgpinel/RLBench/blob/master/rlbench/backend/utils.py
"""

import numpy as np

DEFAULT_RGB_SCALE_FACTOR = 256000.0

DEFAULT_GRAY_SCALE_FACTOR = {
    np.uint8: 100.0,
    np.uint16: 1000.0,
    np.int32: DEFAULT_RGB_SCALE_FACTOR
}


def image_to_float_array(image, scale_factor=None):
    """Recovers the depth values from an image.

    Reverses the depth to image conversion performed by FloatArrayToRgbImage or
    FloatArrayToGrayImage.

    The image is treated as an array of fixed point depth values.  Each
    value is converted to float and scaled by the inverse of the factor
    that was used to generate the Image object from depth values.  If
    scale_factor is specified, it should be the same value that was
    specified in the original conversion.

    The result of this function should be equal to the original input
    within the precision of the conversion.

    Args:
    image: Depth image output of FloatArrayTo[Format]Image.
    scale_factor: Fixed point scale factor.

    Returns:
    A 2D floating point numpy array representing a depth image.

    """
    image_array = np.array(image)
    image_dtype = image_array.dtype
    image_shape = image_array.shape

    channels = image_shape[2] if len(image_shape) > 2 else 1
    assert 2 <= len(image_shape) <= 3
    if channels == 3:
        # RGB image needs to be converted to 24 bit integer.
        float_array = np.sum(image_array * [65536, 256, 1], axis=2)
        if scale_factor is None:
            scale_factor = DEFAULT_RGB_SCALE_FACTOR
    else:
        if scale_factor is None:
            scale_factor = DEFAULT_GRAY_SCALE_FACTOR[image_dtype.type]
        float_array = image_array.astype(np.float32)
    scaled_array = float_array / scale_factor
    return scaled_array


def get_real_metric_depth(depth_image, near, far):
    '''
    Args:
        - depth_images: np.array, (H, W)
        - near, far: using near and far to recover depth
    Returns:
        - metric depths: np.array, (H, W)
    '''
    depth_image = np.maximum(depth_image * (far - near) + near, 0)
    return depth_image
