"""Shared configuration for the Frozen In Flames offline video model app.

Phase one defaults are deliberately small so the whole pipeline trains and
runs on CPU-only hardware. Every value can be raised in phase two without
changing the pipeline shape.
"""

FRAME_SIZE = 64          # training frame edge length in pixels (square crop)
DISPLAY_SIZE = 256       # generated videos are upscaled to this edge for viewing
CLIP_FPS = 8             # normalized clip frame rate
CLIP_SIZE = 128          # normalized clip edge length in pixels
LATENT_DIM = 128         # VAE latent vector length
MAX_FRAMES_PER_CLIP = 120  # phase one cap so CPU training stays in minutes
DEFAULT_STEPS = 48       # frames in a generated sample (48 at 8 fps = 6 s)
OUTPUT_FPS = 8
