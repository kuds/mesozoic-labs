"""Small, consistently timed GIFs of MuJoCo reference trials (requires the viz extra)."""

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageFont


@lru_cache(maxsize=16)
def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def save_gif(path: Path, frames: list[Image.Image], interval_ms: int, colors: tuple[str, ...]) -> None:
    """Use one sampled palette across the clip so static colors do not flicker."""
    sample_indices = sorted({i * (len(frames) - 1) // 7 for i in range(8)})
    swatch = Image.new("RGB", (192, 128 * len(sample_indices)))
    for i, frame_index in enumerate(sample_indices):
        swatch.paste(frames[frame_index].resize((192, 128)), (0, i * 128))
    palette = swatch.quantize(128 - len(colors))
    base_colors = palette.getpalette()
    assert base_colors is not None  # quantize returns a P-mode image with an RGB palette
    rgb = base_colors[: (128 - len(colors)) * 3]
    for color in colors:
        rgb.extend(ImageColor.getrgb(color))
    palette.putpalette(rgb)
    paletted = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    paletted[0].save(path, save_all=True, append_images=paletted[1:], duration=interval_ms, loop=0, optimize=True)
