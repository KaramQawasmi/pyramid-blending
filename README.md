# Pyramid Blending and Hybrid Images

Combines images by frequency, with Gaussian and Laplacian pyramids written from scratch in NumPy.

## Seamless blending

| Image 1 | Image 2 | Mask | Result |
|---|---|---|---|
| ![Dog](images/dog.jpg) | ![Cat](images/cat.jpg) | ![Circular mask](images/mask.jpg) | ![Dog face blended into cat](images/blended_final.jpg) |

Each image is split into a Laplacian pyramid, and the mask into a Gaussian pyramid. Every level is blended separately and the result is rebuilt from coarse to fine, so broad colours mix smoothly while fine detail stays sharp.

## Hybrid images

| Seen from far | Seen up close | Hybrid |
|---|---|---|
| ![Smiling portrait](images/low.jpg) | ![Neutral portrait](images/high.jpg) | ![Hybrid portrait](images/hybrid_final.jpg) |

The low frequencies of one portrait are added to the high frequencies of another. Look at the result up close, then from across the room.

## Usage

```bash
pip install -r requirements.txt
```

```python
from blending import load_image, load_image_gray, blend_images_seamlessly

result = blend_images_seamlessly(
    load_image("dog.png"), load_image("cat.png"), load_image_gray("mask.png"), num_levels=5
)
```

Both images and the mask must have the same size, with sides divisible by 16 for five levels.

## What I learned

My first blend had neon halos, caused by two bugs: clipping the pyramid levels, which erased the negative Laplacian values, and using the wrong gain when upsampling. The kernel is applied once per axis, so it needs a gain of 2, not 4.

---
Built for the Image Processing course (67829) at the Hebrew University of Jerusalem.
