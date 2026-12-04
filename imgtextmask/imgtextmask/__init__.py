"""imgtextmask：字形轮廓驱动的文本抗锯齿覆盖度与并集掩码（仅标准库）。"""

from .core import (  # noqa: F401
    CanvasSizeError,
    FontSizeError,
    GlyphError,
    InvalidCanvasSizeError,
    InvalidFontSizeError,
    InvalidGlyphError,
    InvalidSizeError,
    TextMask,
    TextMaskError,
)

__all__ = [
    "TextMask",
    "TextMaskError",
    "InvalidCanvasSizeError",
    "InvalidGlyphError",
    "InvalidFontSizeError",
    "CanvasSizeError",
    "GlyphError",
    "FontSizeError",
    "InvalidSizeError",
]
