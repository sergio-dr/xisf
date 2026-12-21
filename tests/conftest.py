"""Shared helpers for the test suite.

Most reader tests build their XISF files by hand rather than with XISF.write(),
so that the decoder is checked against the specification and not merely against
this package's own encoder.
"""

import base64
import zlib
import xml.etree.ElementTree as ET

import lz4.block
import numpy as np
import pytest
import zstandard

from xisf import XISF

# XISF 1.0 spec, 9.5: a header begins with this exact XML declaration
XML_DECL = '<?xml version="1.0" encoding="UTF-8"?>'
ROOT_ATTRS = " ".join(f'{k}="{v}"' for k, v in XISF._xisf_attrs.items())

CODECS = ["zlib", "lz4", "lz4hc", "zstd"]

# Independent implementations of the codecs, so that decoding is not tested
# only against what XISF._compress() produces
COMPRESSORS = {
    "zlib": zlib.compress,
    "lz4": lambda b: lz4.block.compress(b, store_size=False),
    "lz4hc": lambda b: lz4.block.compress(
        b, mode="high_compression", compression=9, store_size=False
    ),
    "zstd": lambda b: zstandard.compress(b, level=3),
}

METADATA = (
    "<Metadata>"
    '<Property id="XISF:CreationTime" type="TimePoint" value="2026-10-21T00:00:00Z"/>'
    '<Property id="XISF:CreatorApplication" type="String">xisf test suite</Property>'
    "</Metadata>"
)


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------


def sample_image(channels=3, width=6, height=4, dtype=np.uint16):
    """A small deterministic channels-last image (its Base16 text has a-f digits)."""
    return np.arange(height * width * channels, dtype=dtype).reshape(height, width, channels)


def ramp_image(width=64, height=48, channels=3, dtype=np.float32):
    """A smooth image that every codec can compress.

    XISF.write() keeps a compressed block only when it is smaller, so a test
    that needs a compressed block cannot use random data.
    """
    y, x = np.mgrid[0:height, 0:width]
    base = (x / width + y / height) / 2
    return np.repeat(base[..., None], channels, axis=2).astype(dtype)


def noisy_image(seed=1, width=64, height=48, channels=3, dtype=np.float32):
    """A smooth image plus noise in the low-order bytes, as in real pixel data.

    Once byte-shuffled it holds byte planes ranging from incompressible (the
    least significant bytes) to highly compressible.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = 0.1 + 0.5 * x / width + 0.2 * y / height
    return (base[..., None] + 0.05 * rng.standard_normal((height, width, channels))).astype(dtype)


def random_image(seed=0, shape=(64, 64, 3)):
    """Uniformly random bytes, which no codec can compress."""
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def planar_bytes(im):
    """Planar model (spec 8.5.3.1): one contiguous run of samples per channel."""
    return np.ascontiguousarray(np.moveaxis(im, -1, 0)).tobytes()


def normal_bytes(im):
    """Normal model (spec 8.5.3.2): the samples of each pixel stored together."""
    return np.ascontiguousarray(im).tobytes()


def image_attrs(im, pixel_storage=None, byte_order=None, bounds=None):
    """The attributes of an <Image> describing a channels-last array.

    pixel_storage and byte_order are omitted when None, so that the spec
    defaults (planar, little-endian) apply. Float images get bounds="0:1",
    since 11.5.2 requires bounds for floating point samples.
    """
    *dims, channels = im.shape
    sample_format = XISF._get_sampleFormat(np.dtype(im.dtype))
    if bounds is None and sample_format.startswith("Float"):
        bounds = "0:1"
    return attr_string(
        geometry=":".join(str(d) for d in [*dims[::-1], channels]),
        sampleFormat=sample_format,
        bounds=bounds,
        colorSpace="RGB" if channels == 3 else "Gray",
        pixelStorage=pixel_storage,
        byteOrder=byte_order,
    )


# --------------------------------------------------------------------------
# Data blocks
# --------------------------------------------------------------------------


def attr_string(**attrs):
    """' name="value"' for every attribute that is not None."""
    return "".join(f' {k}="{v}"' for k, v in attrs.items() if v is not None)


def compress(raw, codec=None, item_size=None):
    """Compress a block as an encoder does: (stored bytes, compression attribute).

    The attribute follows spec 10.6, 'codec:size', or 'codec+sh:size:item_size'
    with byte shuffling. Without a codec the block is returned as is, and None.
    """
    if not codec:
        return raw, None
    if item_size:
        return (
            COMPRESSORS[codec](XISF._shuffle(raw, item_size)),
            f"{codec}+sh:{len(raw)}:{item_size}",
        )
    return COMPRESSORS[codec](raw), f"{codec}:{len(raw)}"


def encode(data, encoding="base64"):
    if encoding == "base64":
        return base64.b64encode(data).decode("ascii")
    if encoding == "hex":
        return data.hex()  # spec 10.3 mandates lowercase Base16
    raise ValueError(encoding)


def block_element(tag, attrs, data, location="inline", encoding="base64",
                  offset=None, children="", **block_attrs):
    """An element serializing `data` as an inline, embedded or attached block.

    block_attrs (compression, subblocks) belong to the element itself, except
    for an embedded block, where spec 10.6 moves them to the child Data element.
    Everything else in attrs, a checksum included, stays on the element.
    """
    block = attr_string(**block_attrs)
    if location == "inline":
        return (
            f'<{tag}{attrs}{block} location="inline:{encoding}">'
            f"{encode(data, encoding)}{children}</{tag}>"
        )
    if location == "embedded":
        return (
            f'<{tag}{attrs} location="embedded">'
            f'<Data encoding="{encoding}"{block}>{encode(data, encoding)}</Data>'
            f"{children}</{tag}>"
        )
    if location == "attachment":
        return (
            f'<{tag}{attrs}{block} location="attachment:{offset}:{len(data)}">'
            f"{children}</{tag}>"
        )
    raise ValueError(location)


def write_monolithic(path, body, attached=b""):
    """Write a monolithic XISF file and return the offset of `attached`.

    body is the header content inside the root element, or a function of the
    offset of the attached data when it has to name that offset. Attached data
    starts at the first 4096-byte boundary after the header, as XISF.write()
    aligns it.
    """
    offset = 0
    while True:
        text = body(offset) if callable(body) else body
        xml = (XML_DECL + f"<xisf {ROOT_ATTRS}>{text}</xisf>").encode("utf-8")
        head = XISF._signature + len(xml).to_bytes(4, "little") + bytes(4) + xml
        start = -(-len(head) // XISF._block_alignment_size) * XISF._block_alignment_size
        if start == offset or not callable(body):
            break
        offset = start
    with open(path, "wb") as f:
        f.write(head + bytes(start - len(head)) + attached)
    return start


def write_image(path, im, location="inline", encoding="base64", codec=None,
                item_size=None, pixel_storage=None, byte_order=None, extra="",
                children="", metadata=METADATA, **block_attrs):
    """Write a file holding one image, serialized exactly as described.

    extra holds additional Image attributes (id, checksum, ...), and children
    any child elements (properties, FITS keywords).
    """
    raw = normal_bytes(im) if pixel_storage == "Normal" else planar_bytes(im)
    data, compression = compress(raw, codec, item_size)
    block_attrs.setdefault("compression", compression)
    attrs = image_attrs(im, pixel_storage, byte_order) + extra

    def body(offset):
        return metadata + block_element(
            "Image", attrs, data, location, encoding, offset, children, **block_attrs
        )

    write_monolithic(path, body, attached=data if location == "attachment" else b"")
    return path


def property_element(pid, ptype, arr, location="inline", encoding="base64",
                     codec=None, item_size=None, extra="", offset=None):
    """A vector, matrix or String <Property> holding `arr` in a data block."""
    if isinstance(arr, str):
        raw, shape = arr.encode("utf-8"), {}
    else:
        arr = np.asarray(arr)
        raw = arr.tobytes()
        shape = (
            {"rows": arr.shape[0], "columns": arr.shape[1]}
            if arr.ndim == 2
            else {"length": arr.size}
        )
    data, compression = compress(raw, codec, item_size)
    attrs = attr_string(id=pid, type=ptype, **shape) + extra
    return block_element(
        "Property", attrs, data, location, encoding, offset, compression=compression
    )


def read_header(path):
    """The parsed XML header of a monolithic XISF file, as written."""
    raw = open(path, "rb").read()
    assert raw[:8] == XISF._signature
    return ET.fromstring(raw[16 : 16 + int.from_bytes(raw[8:12], "little")])


def find_element(root, tag, **attrs):
    """The first element with the given local tag name and attribute values."""
    for e in root.iter():
        if e.tag.rpartition("}")[2] == tag and all(e.get(k) == v for k, v in attrs.items()):
            return e
    raise AssertionError(f"no <{tag} {attrs}> in the header")


def attached_block(path, tag="Image"):
    """(offset, bytes) of the attached data block of the first `tag` element."""
    location = find_element(read_header(path), tag).get("location")
    _, pos, size = location.split(":")
    pos, size = int(pos), int(size)
    return pos, open(path, "rb").read()[pos : pos + size]


@pytest.fixture
def make_file(tmp_path):
    """Factory writing a monolithic XISF file from a header body."""

    def _make(body, attached=b"", name="test.xisf"):
        path = tmp_path / name
        write_monolithic(path, body, attached=attached)
        return path

    return _make
