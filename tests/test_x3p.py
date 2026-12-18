import io
import zipfile

import numpy as np
from PIL import Image

from gunmatch.x3p import read_x3p

XML = """<?xml version="1.0" encoding="UTF-8"?><ISO5436><Record1><Axes>
<CX><AxisType>I</AxisType><DataType>D</DataType><Increment>3.125e-006</Increment></CX>
<CY><AxisType>I</AxisType><DataType>D</DataType><Increment>3.125e-006</Increment></CY>
<CZ><AxisType>A</AxisType><DataType>D</DataType><Increment>1</Increment></CZ>
</Axes></Record1><Record3><MatrixDimension><SizeX>{nx}</SizeX><SizeY>{ny}</SizeY>
<SizeZ>1</SizeZ></MatrixDimension><DataLink><PointDataLink>bindata/data.bin</PointDataLink>
</DataLink><Mask><Background>#cd7f32</Background></Mask></Record3></ISO5436>"""


def test_read_x3p_roundtrip(tmp_path):
    ny, nx = 6, 8
    z_m = np.random.default_rng(0).normal(size=(ny, nx)) * 1e-5      # metres
    z_m[0, 0] = np.nan
    region = np.zeros((ny, nx), bool); region[2:5, 3:7] = True
    img = np.zeros((ny, nx, 3), np.uint8); img[:] = (205, 127, 50)
    img[region] = (255, 0, 0)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="PNG")

    p = tmp_path / "t.x3p"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("main.xml", XML.format(nx=nx, ny=ny))
        zf.writestr("bindata/data.bin", z_m.astype("<f8").tobytes())
        zf.writestr("bindata/mask.png", buf.getvalue())

    z, px, mask = read_x3p(p)
    assert z.shape == (ny, nx)
    assert abs(px - 3.125) < 1e-9
    assert np.isnan(z[0, 0])
    assert np.allclose(z[1:], z_m[1:] * 1e6)
    assert (mask == region).all()