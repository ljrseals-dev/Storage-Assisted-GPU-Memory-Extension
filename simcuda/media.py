"""Bounded, offline GIF decoding, frame transforms, and deterministic encoding.

All image work in this module is CPU/Pillow work. It does not dispatch image
kernels to CUDA or claim GPU acceleration.
"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
from PIL import Image, ImageSequence, UnidentifiedImageError

DEFAULT_MAX_FRAMES = 500
DEFAULT_MAX_PIXELS = 16_000_000
MAX_FRAME_DURATION_MS = 60_000


@dataclass(frozen=True)
class GifFrame:
    """One composited RGBA frame and its display duration."""
    pixels: np.ndarray
    duration_ms: int


@dataclass(frozen=True)
class GifAnimation:
    """Decoded animation metadata and full-canvas RGBA frames."""
    width: int
    height: int
    frames: tuple[GifFrame, ...]
    loop: int = 0

    @property
    def frame_count(self) -> int:
        return len(self.frames)


def _open_source(source: str | Path | bytes | bytearray | BinaryIO):
    if isinstance(source, (bytes, bytearray)):
        return Image.open(BytesIO(source))
    return Image.open(source)


def decode_gif(
    source: str | Path | bytes | bytearray | BinaryIO,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    default_duration_ms: int = 100,
) -> GifAnimation:
    """Decode a GIF into bounded, composited RGBA frames without network access."""
    if (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
            or isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 1):
        raise ValueError("max_frames and max_pixels must be positive integers")
    if (isinstance(default_duration_ms, bool) or not isinstance(default_duration_ms, int)
            or not 1 <= default_duration_ms <= MAX_FRAME_DURATION_MS):
        raise ValueError("default_duration_ms is outside the supported range")

    try:
        opened = _open_source(source)
    except (UnidentifiedImageError, OSError, SyntaxError, TypeError, Image.DecompressionBombError) as exc:
        raise ValueError("input is not a GIF or is not a readable GIF image") from exc

    try:
        with opened as image:
            if image.format != "GIF":
                raise ValueError("input is not a GIF image")
            width, height = image.size
            if width < 1 or height < 1 or width * height > max_pixels:
                raise ValueError("GIF canvas exceeds the configured pixel limit")
    
            frames: list[GifFrame] = []
            for frame in ImageSequence.Iterator(image):
                if len(frames) >= max_frames:
                    raise ValueError("GIF exceeds the configured frame limit")
                # Pillow's iterator exposes each frame with GIF disposal/compositing
                # applied on the logical canvas; copy before the source advances.
                rgba = np.asarray(frame.convert("RGBA"), dtype=np.uint8).copy()
                if rgba.shape != (height, width, 4):
                    raise ValueError("GIF frame dimensions changed unexpectedly")
                duration = int(frame.info.get("duration", default_duration_ms))
                if duration < 0 or duration > MAX_FRAME_DURATION_MS:
                    raise ValueError("GIF frame duration is outside the supported range")
                frames.append(GifFrame(rgba, duration or default_duration_ms))
    
            if not frames:
                raise ValueError("GIF contains no frames")
            return GifAnimation(width, height, tuple(frames), int(image.info.get("loop", 0)))
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("malformed or unreadable GIF input") from exc


def transform_frames(
    animation: GifAnimation,
    transform: Callable[[np.ndarray], np.ndarray],
) -> GifAnimation:
    """Apply a caller-supplied CPU transform independently to each RGBA frame."""
    if not animation.frames:
        raise ValueError("animation must contain at least one frame")
    output: list[GifFrame] = []
    for frame in animation.frames:
        pixels = np.asarray(transform(frame.pixels.copy()))
        if pixels.dtype != np.uint8 or pixels.shape != (animation.height, animation.width, 4):
            raise ValueError("frame transform must return uint8 RGBA pixels of the original size")
        output.append(GifFrame(pixels.copy(), frame.duration_ms))
    return GifAnimation(animation.width, animation.height, tuple(output), animation.loop)


def grayscale(animation: GifAnimation) -> GifAnimation:
    """Convert RGB channels to deterministic luma while preserving alpha and timing."""
    def to_gray(rgba: np.ndarray) -> np.ndarray:
        rgb = rgba[..., :3].astype(np.float32)
        luma = np.rint(rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722)
        result = rgba.copy()
        result[..., :3] = np.clip(luma, 0, 255).astype(np.uint8)[..., None]
        return result
    return transform_frames(animation, to_gray)


def encode_gif(animation: GifAnimation, destination: str | Path | None = None) -> bytes:
    """Encode full-canvas RGBA frames as a GIF; optionally write the resulting bytes."""
    if not animation.frames:
        raise ValueError("animation must contain at least one frame")
    if animation.width < 1 or animation.height < 1:
        raise ValueError("animation dimensions must be positive")

    encoded_frames: list[Image.Image] = []
    durations: list[int] = []
    for frame in animation.frames:
        pixels = np.asarray(frame.pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (animation.height, animation.width, 4):
            raise ValueError("frames must be uint8 RGBA arrays matching the animation canvas")
        if not 1 <= int(frame.duration_ms) <= MAX_FRAME_DURATION_MS:
            raise ValueError("frame duration is outside the supported range")
        # GIF has binary transparency. Reserve palette index 255 for pixels
        # whose alpha is below 128; opaque RGB colors are quantized to 255 entries.
        rgb = Image.fromarray(pixels[..., :3], mode="RGB")
        indexed = rgb.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        palette = list(indexed.getpalette() or [])
        palette.extend([0] * (768 - len(palette)))
        palette[765:768] = [0, 0, 0]
        indexed.putpalette(palette)
        transparent = Image.fromarray((pixels[..., 3] < 128).astype(np.uint8) * 255, mode="L")
        indexed.paste(255, mask=transparent)
        indexed.info["transparency"] = 255
        encoded_frames.append(indexed)
        durations.append(int(frame.duration_ms))

    buffer = BytesIO()
    encoded_frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=encoded_frames[1:],
        duration=durations,
        loop=max(0, int(animation.loop)),
        disposal=2,
        transparency=255,
        optimize=False,
    )
    payload = buffer.getvalue()
    if destination is not None:
        Path(destination).write_bytes(payload)
    return payload
