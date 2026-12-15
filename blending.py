
import numpy as np
import mediapy as mp


################################################            ################################################
################################################    TASK 1  ################################################
################################################            ################################################

# 1D Gaussian-like kernel: (1, 4, 6, 4, 1) / 16
K = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0


def load_image(path):
    img = mp.read_image(path)
    img = img.astype(np.float32) / 255.0
    return img


def convolve_1d_reflect(arr, kernel, axis):
    """
    Apply 1D convolution with reflection padding along a specific axis.
    """
    pad_size = len(kernel) // 2

    # 1. Pad the specific axis with reflection
    # If axis=0, we pad top/bottom. If axis=1, we pad left/right.
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (pad_size, pad_size)

    padded = np.pad(arr, pad_width, mode='reflect')

    # 2. Convolve
    out = np.apply_along_axis(
        lambda m: np.convolve(m, kernel, mode='valid'),
        axis=axis,
        arr=padded
    )
    return out


def blur_separable(image, kernel):
    """
    Blur RGB image with separable 1D kernel using reflection padding.
    """
    # Blur Vertical (Axis 0)
    temp = convolve_1d_reflect(image, kernel, axis=0)

    # Blur Horizontal (Axis 1)
    out = convolve_1d_reflect(temp, kernel, axis=1)

    return out


def downsample(image):
    """
    Blur -> Subsample.
    """
    blurred = blur_separable(image, K)
    # Subsample every second pixel
    small = blurred[::2, ::2, :]
    return small


def expand(image):
    """
    Upsample (insert zeros) -> Blur.
    target_shape: (H, W) tuple to crop the result exactly (handle odd sizes).
    """
    H, W, C = image.shape

    # 1. Create empty double size
    # We calculate size based on input, but we might crop later
    large = np.zeros((H * 2, W * 2, C), dtype=np.float32)

    # 2. Insert values
    large[::2, ::2, :] = image

    # 3. Blur
    blurred = blur_separable(large, K * 2)

    return blurred


def gaussian_pyramid(image, num_levels):
    pyramid = [image]
    current = image
    for _ in range(1, num_levels):
        current = downsample(current)
        pyramid.append(current)
    return pyramid


def laplacian_pyramid(image, num_levels):
    gauss_pyr = gaussian_pyramid(image, num_levels)
    laplacian_pyr = []

    for i in range(num_levels - 1):
        current = gauss_pyr[i]
        next_level = gauss_pyr[i + 1]

        expanded = expand(next_level)

        laplacian = current - expanded

        laplacian_pyr.append(laplacian)

    laplacian_pyr.append(gauss_pyr[-1])
    return laplacian_pyr


def blend_images_seamlessly(img1, img2, mask, num_levels=5):
    """
    img1, img2: (H, W, 3) *or* (H, W) float32 in [0, 1]
    mask:       (H, W)     float32 in [0, 1], where 1 means img1, 0 means img2
    """

    # ---- 1. Normalize input shapes ----
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)


    # ---- 2. Build pyramids ----
    lap_pyr1 = laplacian_pyramid(img1, num_levels)
    lap_pyr2 = laplacian_pyramid(img2, num_levels)

    # mask pyramid: (H,W,1) through the Gaussian pyramid
    gauss_pyr_mask = gaussian_pyramid(mask[..., None], num_levels)

    # ---- 3. Blend each level ----
    blended_pyr = []
    for L1, L2, M in zip(lap_pyr1, lap_pyr2, gauss_pyr_mask):
        # M: (H,W,1), L1/L2: (H,W,C) with C=1 or 3
        blended_level = M * L1 + (1.0 - M) * L2
        blended_pyr.append(blended_level)

    # ---- 4. Reconstruct from Laplacian pyramid ----
    blended_image = blended_pyr[-1]
    for level in reversed(blended_pyr[:-1]):
        blended_image = expand(blended_image)
        if blended_image.shape != level.shape:
            blended_image = blended_image[:level.shape[0], :level.shape[1], :]
        blended_image = blended_image + level

    blended_image = np.clip(blended_image, 0.0, 1.0)


    return blended_image


################################################            ################################################
################################################    TASK 2  ################################################
################################################            ################################################

def load_image_gray(path):
    img = mp.read_image(path)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    # If RGB, convert to grayscale
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
    return img




def get_gaussian_kernel_1d(sigma, size):
    if size % 2 == 0:
        size += 1  # Ensure odd size for symmetry

    # Create a grid of points centered around 0 (e.g., [-2, -1, 0, 1, 2])
    x = np.linspace(-(size // 2), size // 2, size)

    # Standard Gaussian formula: e^(-x^2 / (2*sigma^2))
    kernel = np.exp(-0.5 * (x / sigma) ** 2)

    # Normalize so sum is 1.0 (avoids brightening/darkening image)
    kernel /= np.sum(kernel)

    return kernel.astype(np.float32)

# --- Define the GLOBAL LARGE KERNEL ---
Use_Sigma = 8.0
Use_Size = int(6 * Use_Sigma) + 1  # Rule of thumb size based on sigma
if Use_Size % 2 == 0: Use_Size += 1
K_LARGE = get_gaussian_kernel_1d(sigma=Use_Sigma, size=Use_Size)



def make_hybrid_image(img_low_src, img_high_src,
                      kernel,
                      num_blurs_low=3,
                      num_blurs_high=1,
                      high_weight=5.0):
    """
    Create a hybrid image using the provided large kernel.
    """

    img_low = img_low_src.astype(np.float32)
    img_high = img_high_src.astype(np.float32)

    for i in range(num_blurs_low):
        low = blur_separable(img_low, kernel)


    for i in range(num_blurs_high):
        smoothed_high = blur_separable(img_high, kernel)

    high = img_high - smoothed_high

    hybrid = low + high_weight * high

    hybrid_clipped = np.clip(hybrid, 0.0, 1.0)


    return hybrid_clipped
