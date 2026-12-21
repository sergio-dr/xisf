"""Tests of the decoder against hand-built files.

Relevant spec sections:

  7       an unsupported object is unavailable; the rest of the unit is not
  7.2     a baseline decoder reads inline, embedded and attached blocks, both
          pixel storage models and both byte orders
  10.3    base64 and (lowercase) hex encodings
  10.4    byteOrder, little-endian when absent
  10.6    the compression attribute, on the child Data element when embedded
  12.1.1  mandatory Image attributes
"""

import sys

import numpy as np
import pytest

from xisf import XISF, XISFError, XISFWarning

from .conftest import (
    CODECS,
    METADATA,
    block_element,
    image_attrs,
    planar_bytes,
    sample_image,
    write_image,
    write_monolithic,
)


def read(path, **kwargs):
    return XISF(str(path)).read_image(0, **kwargs)


# --------------------------------------------------------------------------
# Locations, encodings and compression
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "location,encoding",
    [("inline", "base64"), ("inline", "hex"), ("embedded", "base64"),
     ("embedded", "hex"), ("attachment", None)],
)
@pytest.mark.parametrize("channels", [1, 3])
def test_block_locations_and_encodings(tmp_path, location, encoding, channels):
    """Regression test for hex: Base16 is lowercase (10.3), which
    base64.b16decode rejected without casefold=True."""
    im = sample_image(channels=channels)
    path = write_image(tmp_path / "t.xisf", im, location, encoding or "base64")
    back = read(path)
    assert back.dtype == im.dtype
    np.testing.assert_array_equal(back, im)
    np.testing.assert_array_equal(read(path, data_format="channels_first"), np.moveaxis(im, -1, 0))


@pytest.mark.parametrize(
    "codec,location,shuffle",
    [("zlib", "embedded", False), ("lz4", "inline", True),
     ("lz4hc", "attachment", False), ("zstd", "embedded", True)],
)
def test_compressed_blocks(tmp_path, codec, location, shuffle):
    """Blocks compressed by independent codec implementations decode exactly."""
    im = sample_image(dtype=np.float32)
    path = write_image(
        tmp_path / "t.xisf", im, location, codec=codec,
        item_size=im.dtype.itemsize if shuffle else None,
    )
    np.testing.assert_array_equal(read(path), im)


@pytest.mark.parametrize("storage", [None, "Planar", "Normal"])
def test_pixel_storage_models(tmp_path, storage):
    """Planar is the default when the attribute is absent (11.5.2)."""
    im = sample_image()
    np.testing.assert_array_equal(read(write_image(tmp_path / "t.xisf", im, pixel_storage=storage)), im)


def test_several_images_in_one_unit(tmp_path):
    a = sample_image(channels=3, width=4, height=2)
    b = sample_image(channels=1, width=3, height=5)
    path = write_image(
        tmp_path / "t.xisf", a, "embedded",
        metadata=METADATA + block_element("Image", image_attrs(b), planar_bytes(b), "embedded"),
    )
    x = XISF(str(path))
    assert len(x.get_images_metadata()) == 2
    # the metadata argument precedes the main image, so b comes first
    np.testing.assert_array_equal(x.read_image(0), b)
    np.testing.assert_array_equal(x.read_image(1), a)


# --------------------------------------------------------------------------
# Byte order (spec 10.4)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "byte_order,storage,dtype",
    [("big", "Planar", ">f4"), ("big", "Normal", ">u2"), ("little", "Planar", "<f8"),
     (None, "Normal", "<u4"), ("big", "Planar", "u1")],
)
def test_byte_order_is_honored(tmp_path, byte_order, storage, dtype):
    """The block is decoded in the declared byte order and returned in the
    machine's. A swapped block is a copy, so it comes back writable, while a
    native one stays a read-only view."""
    native = sample_image(dtype=np.dtype(dtype).newbyteorder("="))
    path = write_image(
        tmp_path / "t.xisf", native.astype(dtype), pixel_storage=storage, byte_order=byte_order
    )
    x = XISF(str(path))
    assert x.get_images_metadata()[0]["byteOrder"] == (byte_order or "little")

    back = x.read_image(0)
    assert back.dtype.isnative
    np.testing.assert_array_equal(back, native)
    swapped = np.dtype(dtype).itemsize > 1 and (byte_order or "little") != sys.byteorder
    assert back.flags.writeable == swapped


def test_invalid_byte_order_is_reported():
    with pytest.raises(XISFError, match="byteOrder"):
        XISF._dtype_for_byte_order(np.dtype("float32"), "middle")


# --------------------------------------------------------------------------
# The compression attribute (spec 10.6)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attribute,expected",
    [
        ("zlib:108", ("zlib", 108, None)),
        ("zstd+sh:96:8", ("zstd+sh", 96, 8)),
        # Parameters are codec-specific, so an unknown codec keeps them opaque:
        # the block becomes unavailable at read time, not the whole unit
        ("jpeg:quality=90:subsampling=420", ("jpeg", None, None)),
    ],
)
def test_compression_attribute_is_parsed(attribute, expected):
    assert XISF._parse_compression(attribute) == expected


@pytest.mark.parametrize(
    "attribute,message",
    [
        ("zlib", "form 'codec:parameters'"),
        (":108", "form 'codec:parameters'"),
        # The item size exists only, and always, with byte shuffling
        ("zlib:108:4", "codec:uncompressed-size"),
        ("zlib+sh:108", r"codec\+sh:uncompressed-size:item-size"),
        ("zlib+sh:108:x", "unsigned integer"),
        ("zlib:-1", "unsigned integer"),
        ("zlib+sh:108:0", "positive"),
    ],
)
def test_malformed_compression_attribute_is_reported(attribute, message):
    with pytest.raises(XISFError, match=message):
        XISF._parse_compression(attribute)


def test_malformed_compression_attribute_fails_open(tmp_path):
    path = write_image(tmp_path / "t.xisf", sample_image(), compression="zlib:abc")
    with pytest.raises(XISFError, match="Malformed compression attribute"):
        XISF(str(path))


# --------------------------------------------------------------------------
# Unsupported and malformed objects (spec 7, 12.1.1)
# --------------------------------------------------------------------------

GOOD = np.arange(4, dtype=np.uint8).reshape(2, 2, 1)


def broken_image(sample_format="UInt8", location="inline:base64", **attrs):
    attrs = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return (
        f'<Image id="broken" geometry="2:2:1" sampleFormat="{sample_format}"'
        f' colorSpace="Gray" location="{location}"{attrs}>AAECAw==</Image>'
    )


@pytest.mark.parametrize(
    "element,warns,error,match",
    [
        (broken_image(sample_format="Int24"), True, XISFError, "is unavailable: sampleFormat Int24"),
        (broken_image(location="url:https://example.com/i.fits"), True, XISFError, "is unavailable"),
        (broken_image(compression="brotli:4"), False, NotImplementedError, "Image broken is not supported"),
        (broken_image(compression="jpeg:quality=90"), False, NotImplementedError, "Image broken is not supported"),
        (broken_image(location="inline:rot13"), False, NotImplementedError, "encoding type 'rot13'"),
        (broken_image(location="embedded"), False, ValueError, "no child Data element"),
    ],
    ids=["sampleFormat", "location", "codec", "codec parameters", "encoding", "no Data element"],
)
def test_unsupported_image_leaves_the_rest_accessible(tmp_path, element, warns, error, match):
    """The unsupported image keeps its slot, so the indices of later images do
    not shift, and reading it says why it is unavailable."""
    path = write_image(tmp_path / "t.xisf", GOOD, metadata=METADATA + element)
    if warns:
        with pytest.warns(XISFWarning, match="not supported"):
            x = XISF(str(path))
        assert "unavailable" in x.get_images_metadata()[0]
    else:
        x = XISF(str(path))

    assert len(x.get_images_metadata()) == 2
    with pytest.raises(error, match=match):
        x.read_image(0)
    np.testing.assert_array_equal(x.read_image(1), GOOD)


@pytest.mark.parametrize("attrs", ["", ' location="inline:base64"', ' sampleFormat="UInt16"'])
def test_missing_mandatory_image_attribute_is_reported(make_file, attrs):
    """Regression test: these surfaced as a bare KeyError."""
    with pytest.raises(XISFError, match="12.1.1"):
        XISF(str(make_file(f"{METADATA}<Image{attrs}>AAAA</Image>")))


def test_xisf_error_is_a_value_error(make_file):
    """Callers already catching ValueError around XISF keep working."""
    with pytest.raises(ValueError):
        XISF(str(make_file(f"{METADATA}<Image>AAAA</Image>")))


def test_signature_is_checked(tmp_path):
    path = tmp_path / "t.xisf"
    write_monolithic(path, METADATA)
    raw = bytearray(path.read_bytes())
    raw[:8] = b"XISF0200"
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="XISF signature"):
        XISF(str(path))
