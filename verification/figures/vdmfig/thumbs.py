"""Video stills in a figure: thumbnail(ax, frame, extent) draws one RGB frame into a box of the axes.

The PDF holds each still at `dpi` (300) pixels per printed inch of its box: the frame is resampled once with Lanczos
to that pixel size and drawn with interpolation 'none', which matplotlib's PDF backend embeds as-is (such images are
never composited or resampled again). The box must have the frame's aspect ratio (within 1 %): a still is never
stretched. Matplotlib's PDF backend stores images losslessly (Flate); it has no JPEG (DCT) option.

tone: optional callable applied to the frame as floats in [0, 1] before resampling, for a clip that prints too dark.
A figure uses at most ONE global curve per clip (same for every frame of it) and states it in its header.

crop_rows(frames) gives the rows [r0, r1) every still of one clip keeps: the paper never names the video source, and
the source logo sits bottom-left in the picture or in a bottom letterbox bar. Rule (main session, 2026-12-08), from the
row means over all stills of the clip used in a figure: r0 = end of the leading run of rows with mean < 12, b = start
of the trailing run of such rows, r1 = min(b, floor(0.85 H)); full width is kept. top_band=True (ruling 2026-12-08,
for a logo in a top corner of the picture) also drops the top band, r0 = max(r0, ceil(0.10 H)); a figure in which any
still shows a top-corner logo sets it for every still it shows. The default leaves the rows as above.
"""
import math

import numpy as np
from PIL import Image

DPI = 300
DARK_ROW = 12.0         # a row whose mean intensity (0-255) over all stills is below this is letterbox
KEEP_FRAC = 0.85        # never keep rows below 0.85 H (where the source logo sits)
TOP_FRAC = 0.10         # top_band=True: never keep rows above ceil(0.10 H) (a logo in a top corner)


def crop_rows(frames, dark=DARK_ROW, keep_frac=KEEP_FRAC, top_band=False):
    """(r0, r1): the rows every still of one clip keeps (frames [N, H, W, 3]: all the clip's stills in a figure)."""
    a = np.asarray(frames, dtype=np.float64)
    if a.ndim != 4 or a.shape[3] != 3:
        raise ValueError("crop_rows needs the clip's stills as [N, H, W, 3], got %s" % (a.shape,))
    rowmean = a.mean(axis=(0, 2, 3))
    bright = np.nonzero(rowmean >= dark)[0]
    if bright.size == 0:
        raise ValueError("every row is darker than %g: nothing to keep" % dark)
    r0, b = int(bright[0]), int(bright[-1]) + 1
    if top_band:
        r0 = max(r0, int(math.ceil(TOP_FRAC * a.shape[1])))
    r1 = min(b, int(math.floor(keep_frac * a.shape[1])))
    if r1 <= r0:
        raise ValueError("the crop keeps no rows (r0 %d, r1 %d)" % (r0, r1))
    return r0, r1


def printed_size_in(ax, extent):
    """Width and height in inches of the data-coordinate box extent = (x0, x1, y0, y1) on ax's figure."""
    x0, x1, y0, y1 = extent
    (px0, py0), (px1, py1) = ax.transData.transform([(x0, y0), (x1, y1)])
    dpi = ax.figure.dpi
    return abs(px1 - px0) / dpi, abs(py1 - py0) / dpi


def thumbnail(ax, frame, extent, dpi=DPI, tone=None, zorder=2):
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("thumbnail needs an RGB uint8 frame [H, W, 3], got %s %s" % (frame.shape, frame.dtype))
    w_in, h_in = printed_size_in(ax, extent)
    aspect_box, aspect_frame = w_in / h_in, frame.shape[1] / float(frame.shape[0])
    if abs(aspect_box / aspect_frame - 1.0) > 0.01:
        raise ValueError("box aspect %.4f differs from the frame's %.4f: a still is never stretched"
                         % (aspect_box, aspect_frame))
    if tone is not None:
        f = np.clip(tone(frame.astype(np.float64) / 255.0), 0.0, 1.0)
        frame = np.round(f * 255.0).astype(np.uint8)
    px = (max(1, int(round(w_in * dpi))), max(1, int(round(h_in * dpi))))
    img = np.asarray(Image.fromarray(frame).resize(px, Image.LANCZOS))
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    im = ax.imshow(img, extent=extent, interpolation="none", aspect="auto", zorder=zorder, resample=False)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return im
