import io as _io
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image

DTYPES = {"D": "<f8", "F": "<f4", "L": "<i4", "I": "<i2"}


def _find(root, name, node=None):
    node = root if node is None else node
    return next((e for e in node.iter() if e.tag.split("}")[-1] == name), None)


def read_x3p(path, with_mask=True):
    """Read an X3P file. Returns (z_um, px_um, mask).

    z_um: (ny, nx) heights in micrometres, NaN where invalid.
    px_um: pixel size in micrometres (mean of x and y).
    mask: boolean (ny, nx), True inside the annotated region (None if no mask).
    """
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("main.xml"))
        nx, ny = int(_find(root, "SizeX").text), int(_find(root, "SizeY").text)
        cx, cy, cz = _find(root, "CX"), _find(root, "CY"), _find(root, "CZ")
        dx = float(_find(root, "Increment", cx).text) * 1e6   # metres -> um
        dy = float(_find(root, "Increment", cy).text) * 1e6
        dtype = DTYPES[_find(root, "DataType", cz).text]
        raw = zf.read(_find(root, "PointDataLink").text)
        z = np.frombuffer(raw, dtype).astype(float).reshape(ny, nx)
        inc = _find(root, "Increment", cz)
        if inc is not None:
            z = z * float(inc.text)
        z[~np.isfinite(z) | (np.abs(z) > 1.0)] = np.nan       # > 1 m is not a height
        z = z * 1e6                                           # metres -> um

        mask = None
        if with_mask and "bindata/mask.png" in zf.namelist():
            img = np.array(Image.open(_io.BytesIO(zf.read("bindata/mask.png"))).convert("RGB"))
            bg = _find(root, "Background")
            bg = bg.text.lstrip("#") if bg is not None and bg.text else "cd7f32"
            bgc = np.array([int(bg[i:i + 2], 16) for i in (0, 2, 4)])
            mask = np.abs(img.astype(int) - bgc).sum(axis=2) > 10   # not background colour
            assert mask.shape == (ny, nx), f"mask {mask.shape} != data {(ny, nx)}"
    return z, (dx + dy) / 2, mask