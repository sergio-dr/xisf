"""Tests of XISF.write(), checked by reading its output back.

Relevant spec sections:

  7.1     a baseline encoder shall write pixel data in the planar model
  8.5.3   planar and normal pixel storage models
  9.5     structure of the XISF header
  10.4    byte order of data blocks
  10.6    compression subblocks; 10.6.1 uncompressed subblocks
  11.4.1  XISF:CompressionCodecs and XISF:CompressionLevel
  11.5.1  geometry is dim1:...:dimN:channel-count, dim1 being the X-axis
  11.5.1  imageType, one of the literals of Table 12
  11.5.1  bounds, required for floating point images
  11.5.2  image id, colorSpace, offset, orientation and uuid
"""

import hashlib
import uuid
import zlib
from datetime import datetime, timedelta, timezone

import lz4.block
import numpy as np
import pytest
import zstandard

from xisf import XISF, XISFError, XISFWarning

from .conftest import (
    CODECS,
    XML_DECL,
    attached_block,
    find_element,
    planar_bytes,
    ramp_image,
    random_image,
    read_header,
    sample_image,
)


def write(tmp_path, im, *args, **kwargs):
    path = tmp_path / "w.xisf"
    XISF.write(str(path), im, *args, **kwargs)
    return path


def written_image(path):
    return find_element(read_header(path), "Image")


# --------------------------------------------------------------------------
# Header and sample formats
# --------------------------------------------------------------------------


def test_header_is_conforming(tmp_path):
    """9.5 and 11.4.1: declaration, root element and mandatory properties."""
    path = write(tmp_path, sample_image(), "my app")
    raw = path.read_bytes()
    assert raw[16:].startswith(XML_DECL.encode())

    root = read_header(path)
    assert root.tag == f"{{{XISF._xml_ns['xisf']}}}xisf"
    assert root.get("version") == "1.0"
    assert not (root.text or "").strip()

    meta = XISF(str(path)).get_file_metadata()
    assert meta["XISF:CreatorApplication"]["value"] == "my app"
    for key in ("XISF:CreationTime", "XISF:CreatorModule", "XISF:CreatorOS",
                "XISF:BlockAlignmentSize"):
        assert key in meta


def test_creation_time_is_a_timepoint(tmp_path):
    """11.4.1 declares XISF:CreationTime of type TimePoint.

    Regression test: write() serialized it as a String.
    """
    path = write(tmp_path, sample_image())
    prop = find_element(read_header(path), "Property", id="XISF:CreationTime")
    assert prop.get("type") == "TimePoint"
    meta = XISF(str(path)).get_file_metadata()
    assert meta["XISF:CreationTime"]["type"] == "TimePoint"

    # A time point should always specify a time zone; this one is UTC
    value = prop.get("value")
    assert value.endswith("Z")
    created = datetime.fromisoformat(value[:-1] + "+00:00")
    assert created.utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - created) < timedelta(minutes=5)


@pytest.mark.parametrize(
    "dtype,sample_format",
    [
        (np.uint8, "UInt8"),
        (np.uint16, "UInt16"),
        (np.uint32, "UInt32"),
        (np.float32, "Float32"),
        (np.float64, "Float64"),
    ],
)
def test_sample_formats_round_trip(tmp_path, dtype, sample_format):
    """Floating point images also need bounds (11.5.2); integer ones omit it."""
    im = sample_image(dtype=dtype)
    path = write(tmp_path, im)

    image = written_image(path)
    assert image.get("sampleFormat") == sample_format
    assert image.get("bounds") == ("0:1" if sample_format.startswith("Float") else None)
    back = XISF(str(path)).read_image(0)
    assert back.dtype == dtype
    np.testing.assert_array_equal(back, im)


def test_data_block_is_written_planar(tmp_path):
    """A baseline encoder shall write the planar model (spec 7.1)."""
    im = sample_image()
    path = write(tmp_path, im, checksum=False)
    assert written_image(path).get("pixelStorage") == "Planar"
    assert path.read_bytes()[-im.nbytes :] == planar_bytes(im)


# --------------------------------------------------------------------------
# Geometry, pixel storage and colorSpace for every supported array shape
# --------------------------------------------------------------------------

# (numpy shape, pixel_storage, geometry, colorSpace, channels_first shape)
LAYOUTS = {
    "1-D": ((6,), None, (6, 1), "Gray", (1, 6)),
    "2-D": ((4, 6), None, (6, 4, 1), "Gray", (1, 4, 6)),
    "HWC inferred": ((4, 6, 3), None, (6, 4, 3), "RGB", (3, 4, 6)),
    "CHW inferred": ((3, 4, 6), None, (6, 4, 3), "RGB", (3, 4, 6)),
    "C1HW inferred": ((1, 4, 6), None, (6, 4, 1), "Gray", (1, 4, 6)),
    # A trailing 4 is neither 1 nor 3, so the default reads a 3-D spatial image
    "ambiguous 3-D": ((4, 6, 4), None, (4, 6, 4, 1), "Gray", (1, 4, 6, 4)),
    # Stating the layout gives a 4-channel image: one nominal Gray channel plus
    # three alpha channels (8.5.1); there is no upper limit on the count
    "4 channels": ((4, 6, 4), "normal", (6, 4, 4), "Gray", (4, 4, 6)),
    "16 channels": ((16, 2, 3), "PLANAR", (3, 2, 16), "Gray", (16, 2, 3)),
    "2 channels": ((2, 3, 6), "Planar", (6, 3, 2), "Gray", (2, 3, 6)),
    "4-D": ((2, 3, 4, 5), None, (5, 4, 3, 2, 1), "Gray", (1, 2, 3, 4, 5)),
    "4-D RGB": ((3, 2, 3, 4, 5), "planar", (5, 4, 3, 2, 3), "RGB", (3, 2, 3, 4, 5)),
    "4-D normal": ((2, 3, 4, 1), "Normal", (4, 3, 2, 1), "Gray", (1, 2, 3, 4)),
}


@pytest.mark.parametrize("case", LAYOUTS.values(), ids=LAYOUTS.keys())
def test_layouts_round_trip(tmp_path, case):
    """Every shape gets a conforming geometry and reads back unchanged.

    Regression test: the writer once set geometry = im_data.shape, so a
    (3, 4, 6) array was serialized as six channels of 3x4 with scrambled
    pixels, and 1-D and 4-D input raised IndexError and TypeError.
    """
    shape, storage, geometry, color_space, cf_shape = case
    im = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    path = write(tmp_path, im, pixel_storage=storage)

    x = XISF(str(path))
    meta = x.get_images_metadata()[0]
    assert meta["geometry"] == geometry
    assert meta["colorSpace"] == color_space

    channels_first = x.read_image(0, data_format="channels_first")
    channels_last = x.read_image(0)
    assert channels_first.shape == cf_shape
    np.testing.assert_array_equal(channels_last, np.moveaxis(channels_first, 0, -1))
    # The input is recovered in whichever layout it was written in
    if channels_first.shape == im.shape:
        np.testing.assert_array_equal(channels_first, im)
    else:
        np.testing.assert_array_equal(channels_last.reshape(im.shape), im)


@pytest.mark.parametrize(
    "im,kwargs,match",
    [
        (np.zeros((), np.uint16), {}, "at least one dimension"),
        (np.zeros((0, 4), np.uint16), {}, "greater than zero"),
        (np.zeros((4, 6, 0), np.uint16), {"pixel_storage": "normal"}, "greater than zero"),
        ([[1, 2], [3, 4]], {}, "ndarray"),
        (np.zeros(6, np.uint16), {"pixel_storage": "planar"}, "at least two dimensions"),
        (np.zeros(6, np.uint16), {"pixel_storage": "normal"}, "at least two dimensions"),
        # The parameter uses the spec names, so keras names are refused loudly
        (np.zeros((2, 3, 4), np.uint16), {"pixel_storage": "channels_last"}, "'planar' or 'normal'"),
        (np.zeros((2, 3, 4), np.uint16), {"pixel_storage": 1}, "'planar' or 'normal'"),
    ],
)
def test_invalid_image_data_is_refused(tmp_path, im, kwargs, match):
    with pytest.raises(XISFError, match=match):
        write(tmp_path, im, **kwargs)


@pytest.mark.parametrize("geometry,match", [("4", "N >= 1"), ("4:0:1", "greater than zero")])
def test_invalid_geometry_is_refused(geometry, match):
    with pytest.raises(XISFError, match=match):
        XISF._parse_geometry(geometry)


# --------------------------------------------------------------------------
# What read_image returns
# --------------------------------------------------------------------------


def test_read_image_is_a_read_only_view(tmp_path):
    """read_image() deliberately does not copy, since copying costs more than
    reading. channels_first is C-contiguous and channels_last a transposed view,
    and .copy() is the documented way to a writable C-contiguous array."""
    im = sample_image()
    x = XISF(str(write(tmp_path, im)))

    for data_format in ("channels_last", "channels_first"):
        a = x.read_image(0, data_format=data_format)
        assert not a.flags.writeable and not a.flags.owndata, data_format
        with pytest.raises(ValueError):
            a[0, 0, 0] = 999
        b = a.copy()
        assert b.flags.writeable and b.flags.c_contiguous, data_format
        b[0, 0, 0] = 999

    assert x.read_image(0, data_format="channels_first").flags.c_contiguous
    assert not x.read_image(0).flags.c_contiguous
    # np.array() keeps the transposed layout unless order='C' is asked for
    assert not np.array(x.read_image(0)).flags.c_contiguous


def test_read_fills_only_the_dicts_given(tmp_path):
    """XISF.read() collects metadata only into the dicts the caller passes.

    Regression test: mutable {} defaults accumulated the metadata of every
    file read across calls.
    """
    im = sample_image()
    path = str(write(tmp_path, im, "t"))
    np.testing.assert_array_equal(XISF.read(path), im)

    im_meta = {}
    XISF.read(path, image_metadata=im_meta)
    assert im_meta["geometry"] == (6, 4, 3)

    im_meta, x_meta = {}, {}
    XISF.read(path, image_metadata=im_meta, xisf_metadata=x_meta)
    assert "geometry" in im_meta and "XISF:CreatorModule" in x_meta


# --------------------------------------------------------------------------
# Image attributes taken from image_metadata: id and offset (spec 11.5.2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("image_id", [None, "MyLight", "_x1", "a0" * 20])
def test_valid_image_id_round_trips(tmp_path, image_id):
    meta = {} if image_id is None else {"id": image_id}
    path = write(tmp_path, np.zeros((4, 6), np.uint16), "t", meta)
    assert XISF(str(path)).get_images_metadata()[0]["id"] == (image_id or "image")


@pytest.mark.parametrize("image_id", ["1image", "has space", "ns:prop", "a-b", "", 42])
def test_invalid_image_id_is_refused(tmp_path, image_id):
    """The id shall match [_a-zA-Z][_a-zA-Z0-9]*, and an encoder shall write
    only conforming units (spec 7), so this raises rather than sanitizing."""
    with pytest.raises(XISFError, match="not a valid XISF image identifier"):
        write(tmp_path, np.zeros((4, 6), np.uint16), "t", {"id": image_id})


@pytest.mark.parametrize("offset,written", [(0.125, "0.125"), ("0.0625", "0.0625"), (0, None)])
def test_offset_is_written(tmp_path, offset, written):
    """A string is accepted, as metadata read from another file holds one, and
    zero, the spec default, is omitted."""
    path = write(tmp_path, np.zeros((4, 6), np.float32), "t", {"offset": offset})
    assert written_image(path).get("offset") == written
    assert XISF(str(path)).get_images_metadata()[0].get("offset") == written


@pytest.mark.parametrize("offset", [-0.5, "nan", "inf", "abc"])
def test_invalid_offset_is_refused(tmp_path, offset):
    """offset shall be a finite, non-negative floating point value."""
    with pytest.raises(XISFError, match="offset"):
        write(tmp_path, np.zeros((4, 6), np.float32), "t", {"offset": offset})


# --------------------------------------------------------------------------
# Byte order (spec 10.4)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [">f4", ">u2"] if np.little_endian else ["<f4", "<u2"])
def test_foreign_byte_order_is_refused(tmp_path, dtype):
    """The block is written as-is, so a non-native array would be misdescribed."""
    with pytest.raises(XISFError, match="byte order"):
        write(tmp_path, np.arange(6, dtype=dtype).reshape(2, 3))


def test_documented_byte_order_conversion_is_accepted(tmp_path):
    """The conversion the error message names is enough, and single-byte
    samples, which have no byte order, are never refused."""
    foreign = np.arange(6, dtype=">f4" if np.little_endian else "<f4").reshape(2, 3)
    for im in (foreign.astype(foreign.dtype.newbyteorder("=")), np.arange(6, dtype=">u1")):
        back = XISF(str(write(tmp_path, im))).read_image(0, data_format="channels_first")
        np.testing.assert_array_equal(back[0], im)


# --------------------------------------------------------------------------
# Compression and the XISF:CompressionCodecs / CompressionLevel properties
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("codec", CODECS)
def test_compressed_round_trip(tmp_path, codec, shuffle):
    """The codec property records '+sh' (11.4.1 gives 'zstd+sh,lz4hc' as an
    example); lz4 has no level, so it has no CompressionLevel property."""
    im = ramp_image()
    path = tmp_path / "c.xisf"
    _, used = XISF.write(str(path), im, "t", codec=codec, shuffle=shuffle)
    assert used == codec + ("+sh" if shuffle else "")

    x = XISF(str(path))
    assert x.get_images_metadata()[0]["compression"][0] == used
    meta = x.get_file_metadata()
    assert meta["XISF:CompressionCodecs"]["value"] == used
    assert ("XISF:CompressionLevel" in meta) == (codec != "lz4")
    np.testing.assert_array_equal(x.read_image(0), im)


def test_compression_level_is_written_on_the_abstract_scale(tmp_path):
    """zstd level 7 is 1 + round(6 * 99 / 21) = 29 on the 1..100 scale."""
    path = tmp_path / "lv.xisf"
    XISF.write(str(path), ramp_image(), "t", codec="zstd", level=7)
    assert XISF(str(path)).get_file_metadata()["XISF:CompressionLevel"]["value"] == 29


@pytest.mark.parametrize(
    "codec_str,level,expected",
    [
        ("zlib", None, 67),  # default 6 of 0..9
        ("zlib", 0, 1),
        ("zlib+sh", 9, 100),  # the modifier is not part of the codec name
        ("lz4hc", None, 73),  # default 9 of 1..12
        ("zstd", None, 10),  # default 3 of 1..22
        ("zstd+sh", 22, 100),
        ("lz4", 5, None),  # lz4 has no compression level
    ],
)
def test_compression_level_mapping(codec_str, level, expected):
    assert XISF._compression_level_property(codec_str, level) == expected


def test_compression_level_of_an_unknown_codec_is_refused():
    with pytest.raises(NotImplementedError, match="Unimplemented compression codec"):
        XISF._compression_level_property("brotli")


@pytest.mark.parametrize("codec", [None, "lz4", "zstd"])
def test_no_compression_metadata_without_a_compressed_block(tmp_path, codec):
    """Compression is kept only if it shrinks the block, so incompressible data
    is written uncompressed, and stale compression properties in the
    xisf_metadata dict, which write() updates in place, are dropped."""
    stale = {
        "XISF:CompressionCodecs": {"id": "XISF:CompressionCodecs", "type": "String", "value": "zstd"},
        "XISF:CompressionLevel": {"id": "XISF:CompressionLevel", "type": "Int", "value": 90},
    }
    path = tmp_path / "raw.xisf"
    _, used = XISF.write(str(path), random_image(), "t", codec=codec, shuffle=True, xisf_metadata=stale)
    assert used is None
    assert written_image(path).get("compression") is None

    meta = XISF(str(path)).get_file_metadata()
    for key in ("XISF:CompressionCodecs", "XISF:CompressionLevel"):
        assert key not in meta and key not in stale


# --------------------------------------------------------------------------
# Compression subblocks (spec 10.6 and 10.6.1)
# --------------------------------------------------------------------------

# Independent decoders, so that the subblocks written are not checked only by
# the reader of this package
DECOMPRESSORS = {
    "zlib": lambda b, u: zlib.decompress(b),
    "lz4": lambda b, u: lz4.block.decompress(b, uncompressed_size=u),
    "lz4hc": lambda b, u: lz4.block.decompress(b, uncompressed_size=u),
    "zstd": lambda b, u: zstandard.decompress(b, max_output_size=u),
}


def subblock_lengths(path):
    attr = written_image(path).get("subblocks")
    return [tuple(int(v) for v in t.split(",")) for t in attr.split(":")]


def decode_subblocks(path, codec):
    """The block as an independent decoder rebuilds it from its subblocks."""
    _, block = attached_block(path)
    chunks, offset = [], 0
    for c, u in subblock_lengths(path):
        stored = block[offset : offset + c]
        offset += c
        chunks.append(stored if c == u else DECOMPRESSORS[codec](stored, u))
    assert offset == len(block)
    return b"".join(chunks)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("codec", CODECS)
def test_subblocks_round_trip(tmp_path, codec, shuffle):
    """Every subblock but the last has subblock_size uncompressed bytes, and
    shuffling applies to the whole block, before its division (spec 10.6)."""
    im = ramp_image()  # 36864 bytes
    path = write(tmp_path, im, "t", codec=codec, shuffle=shuffle, subblock_size=5000, threads=3)

    lengths = subblock_lengths(path)
    assert [u for _, u in lengths] == [5000] * 7 + [1864]
    assert all(c < u for c, u in lengths)
    raw = planar_bytes(im)
    assert decode_subblocks(path, codec) == (XISF._shuffle(raw, 4) if shuffle else raw)
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), im)


@pytest.mark.parametrize("threads", [None, 1, 2, 16])
def test_output_does_not_depend_on_threads(tmp_path, threads):
    im = ramp_image()
    reference = write(tmp_path, im, codec="zstd", shuffle=True, subblock_size=4096, threads=1)
    reference_block = attached_block(reference)[1]
    other = tmp_path / "other.xisf"
    XISF.write(str(other), im, codec="zstd", shuffle=True, subblock_size=4096, threads=threads)
    assert attached_block(other)[1] == reference_block


@pytest.mark.parametrize("codec", CODECS)
def test_incompressible_subblocks_are_stored_uncompressed(tmp_path, codec):
    """A subblock that compression does not shorten is stored unmodified, so
    that every compressed subblock has c < u (spec 10.6.1)."""
    im = np.zeros((64, 64, 3), dtype=np.uint8)
    im[:32] = random_image(shape=(32, 64, 3))  # the first half of each channel plane
    path = write(tmp_path, im, codec=codec, subblock_size=1024)

    lengths = subblock_lengths(path)
    assert any(c == u for c, u in lengths) and any(c < u for c, u in lengths)
    assert all(c <= u for c, u in lengths)
    assert decode_subblocks(path, codec) == planar_bytes(im)
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), im)


def test_block_of_incompressible_subblocks_is_not_compressed(tmp_path):
    """If no subblock can be shortened, the block is written without a
    compression attribute (spec 10.6.1)."""
    path = tmp_path / "raw.xisf"
    _, used = XISF.write(str(path), random_image(), codec="zstd", subblock_size=1000)
    assert used is None
    image = written_image(path)
    assert image.get("compression") is None and image.get("subblocks") is None
    assert "XISF:CompressionCodecs" not in XISF(str(path)).get_file_metadata()


@pytest.mark.parametrize("subblock_size", [None, 36864, 10**9])
def test_no_subblocks_attribute_without_division(tmp_path, subblock_size):
    """With subblock_size None, or no smaller than the block, the block is
    compressed at once, exactly as before subblocks were supported."""
    im = ramp_image()
    path = write(tmp_path, im, codec="lz4hc", shuffle=True, subblock_size=subblock_size)
    assert written_image(path).get("subblocks") is None
    assert attached_block(path)[1] == XISF._compress(planar_bytes(im), "lz4hc", None, True, 4)


def test_default_subblock_size_is_4_mib(tmp_path):
    im = ramp_image(width=1100, height=1000, channels=1)  # 4.4 MB of Float32
    path = write(tmp_path, im, codec="lz4")
    assert [u for _, u in subblock_lengths(path)] == [4 * 1024 * 1024, im.nbytes - 4 * 1024 * 1024]
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), im)


def test_checksum_covers_the_subblocks_as_stored(tmp_path):
    """The checksum of a compressed block is that of its stored data (10.6.2)."""
    path = write(tmp_path, ramp_image(), codec="zlib", subblock_size=3000)
    digest = hashlib.sha1(attached_block(path)[1]).hexdigest()
    assert written_image(path).get("checksum") == f"sha-1:{digest}"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"subblock_size": 0}, "subblock_size must be a positive"),
        ({"subblock_size": -1}, "subblock_size must be a positive"),
        ({"subblock_size": 1.5}, "subblock_size must be a positive"),
        ({"subblock_size": True}, "subblock_size must be a positive"),
        ({"subblock_size": 2**31, "codec": "lz4"}, "exceeds the largest block"),
        ({"threads": 0}, "threads must be a positive"),
        ({"threads": "4"}, "threads must be a positive"),
    ],
)
def test_invalid_subblock_arguments_are_refused(tmp_path, kwargs, match):
    kwargs = {"codec": "zstd", **kwargs}
    with pytest.raises(XISFError, match=match):
        write(tmp_path, ramp_image(), **kwargs)


def test_subblock_arguments_are_ignored_without_compression(tmp_path):
    path = write(tmp_path, ramp_image(), subblock_size=0, threads=0)
    assert written_image(path).get("compression") is None


# --------------------------------------------------------------------------
# Image type (spec 11.5.1)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("image_type", XISF._image_types)
def test_image_type_round_trips(tmp_path, image_type):
    im = sample_image(channels=1, dtype=np.uint8)
    path = write(tmp_path, im, image_metadata={"imageType": image_type})
    assert written_image(path).get("imageType") == image_type
    assert XISF(str(path)).get_images_metadata()[0]["imageType"] == image_type


def test_image_type_is_omitted_when_absent(tmp_path):
    assert written_image(write(tmp_path, sample_image())).get("imageType") is None


def test_image_type_survives_a_read_write_cycle(tmp_path):
    """The reader stores the attribute under the key write() takes."""
    first = write(tmp_path, ramp_image(), image_metadata={"imageType": "MasterLight"})
    x = XISF(str(first))
    second = tmp_path / "second.xisf"
    XISF.write(str(second), x.read_image(0), image_metadata=x.get_images_metadata()[0])
    assert written_image(second).get("imageType") == "MasterLight"


@pytest.mark.parametrize("image_type", ["light", "LIGHT", "Master Light", "Science", "", 3])
def test_invalid_image_type_is_refused(tmp_path, image_type):
    with pytest.raises(XISFError, match="not a valid imageType value"):
        write(tmp_path, sample_image(), image_metadata={"imageType": image_type})


@pytest.mark.parametrize("image_type", ["BinaryRejectionMapHigh", "BinaryRejectionMapLow"])
def test_binary_rejection_map_should_be_uint8(tmp_path, image_type):
    im = sample_image(channels=1, dtype=np.uint16)
    with pytest.warns(XISFWarning, match="8-bit unsigned integer"):
        path = write(tmp_path, im, image_metadata={"imageType": image_type})
    assert written_image(path).get("imageType") == image_type


# --------------------------------------------------------------------------
# bounds (spec 11.5.1)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,bounds,written",
    [
        (np.float32, None, "0:1"),  # required for float images, [0, 1] assumed
        (np.float64, "0:65535", "0:65535"),
        (np.float32, (-0.5, 2.25), "-0.5:2.25"),
        (np.float32, "0.0:1.0", "0:1"),
        (np.uint16, None, None),
        (np.uint16, "0:65535", None),  # the default range should not be specified
        (np.uint8, (0, 255), None),
        (np.uint16, "0:4095", "0:4095"),  # e.g. a 12-bit sensor
        (np.uint32, "100:200", "100:200"),
    ],
)
def test_bounds_are_written(tmp_path, dtype, bounds, written):
    im = sample_image(dtype=dtype)
    meta = {} if bounds is None else {"bounds": bounds}
    path = write(tmp_path, im, image_metadata=meta)
    assert written_image(path).get("bounds") == written


@pytest.mark.parametrize(
    "bounds", ["1:0", "1:1", "0:inf", "nan:1", "0:1:2", "a:b", "0", (0,), (0, 1, 2), 5]
)
def test_invalid_bounds_are_refused(tmp_path, bounds):
    with pytest.raises(XISFError, match="Image bounds"):
        write(tmp_path, ramp_image(), image_metadata={"bounds": bounds})


# --------------------------------------------------------------------------
# colorSpace (spec 11.5.2, Table 14)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "channels,color_space",
    [(3, "CIELab"), (3, "RGB"), (4, "RGB"), (4, "CIELab"), (1, "Gray"), (2, "Gray")],
)
def test_color_space_is_written(tmp_path, channels, color_space):
    im = sample_image(channels=channels)
    # Only 1 or 3 trailing channels are inferred, so the layout is given
    path = write(tmp_path, im, image_metadata={"colorSpace": color_space}, pixel_storage="normal")
    assert written_image(path).get("colorSpace") == color_space
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), im)


@pytest.mark.parametrize("channels,expected", [(1, "Gray"), (3, "RGB"), (4, "Gray")])
def test_color_space_is_derived_when_absent(tmp_path, channels, expected):
    path = write(tmp_path, sample_image(channels=channels), pixel_storage="normal")
    assert written_image(path).get("colorSpace") == expected


@pytest.mark.parametrize(
    "channels,color_space,match",
    [
        (3, "rgb", "not a valid colorSpace"),
        (3, "Lab", "not a valid colorSpace"),
        (1, "RGB", "3 nominal channels"),
        (2, "CIELab", "3 nominal channels"),
    ],
)
def test_invalid_color_space_is_refused(tmp_path, channels, color_space, match):
    with pytest.raises(XISFError, match=match):
        write(
            tmp_path, sample_image(channels=channels), pixel_storage="normal",
            image_metadata={"colorSpace": color_space},
        )


def test_gray_color_space_for_three_channels_warns(tmp_path):
    with pytest.warns(XISFWarning, match="two alpha channels"):
        path = write(tmp_path, sample_image(channels=3), image_metadata={"colorSpace": "Gray"})
    assert written_image(path).get("colorSpace") == "Gray"


# --------------------------------------------------------------------------
# orientation (spec 11.5.2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", XISF._orientations)
def test_orientation_round_trips(tmp_path, orientation):
    im = sample_image()
    path = write(tmp_path, im, image_metadata={"orientation": orientation})
    x = XISF(str(path))
    assert x.get_images_metadata()[0]["orientation"] == orientation
    # The data are written, and read, as given: orientation is only a hint
    np.testing.assert_array_equal(x.read_image(0), im)


@pytest.mark.parametrize("orientation", ["270", "-180", "flip;90", "90; flip", 90, ""])
def test_invalid_orientation_is_refused(tmp_path, orientation):
    with pytest.raises(XISFError, match="not a valid orientation"):
        write(tmp_path, sample_image(), image_metadata={"orientation": orientation})


def test_orientation_is_omitted_when_absent(tmp_path):
    assert written_image(write(tmp_path, sample_image())).get("orientation") is None


# --------------------------------------------------------------------------
# uuid (spec 11.5.2)
# --------------------------------------------------------------------------

V4 = "c5c93b6d-9072-4e85-9548-1a5391377683"  # the example of the spec


@pytest.mark.parametrize("value", [V4, V4.upper(), uuid.UUID(V4)])
def test_uuid_is_written_in_canonical_lowercase_form(tmp_path, value):
    path = write(tmp_path, sample_image(), image_metadata={"uuid": value})
    assert XISF(str(path)).get_images_metadata()[0]["uuid"] == V4


def test_uuid_true_generates_a_version_4_uuid(tmp_path):
    first = written_image(write(tmp_path, sample_image(), image_metadata={"uuid": True})).get("uuid")
    second_path = tmp_path / "second.xisf"
    XISF.write(str(second_path), sample_image(), image_metadata={"uuid": True})
    second = written_image(second_path).get("uuid")
    assert uuid.UUID(first).version == 4 and str(uuid.UUID(first)) == first
    assert first != second


@pytest.mark.parametrize("value", [None, False])
def test_uuid_is_omitted_when_absent(tmp_path, value):
    path = write(tmp_path, sample_image(), image_metadata={"uuid": value})
    assert written_image(path).get("uuid") is None


@pytest.mark.parametrize(
    "value,match",
    [
        ("{" + V4 + "}", "canonical form"),
        (V4.replace("-", ""), "canonical form"),
        ("urn:uuid:" + V4, "canonical form"),
        ("not-a-uuid", "canonical form"),
        (12345, "canonical form"),
        # A fixed version-1 UUID: uuid.uuid1() would change the test ID on
        # every collection, so an IDE could not rerun the test it discovered
        ("c5c93b6d-9072-1e85-9548-1a5391377683", "not a version 4"),
        ("c5c93b6d-9072-4e85-c548-1a5391377683", "not a version 4"),  # wrong variant
    ],
)
def test_invalid_uuid_is_refused(tmp_path, value, match):
    with pytest.raises(XISFError, match=match):
        write(tmp_path, sample_image(), image_metadata={"uuid": value})


def test_optional_attributes_survive_a_read_write_cycle(tmp_path):
    meta = {
        "imageType": "MasterFlat",
        "bounds": "0:4",
        "colorSpace": "CIELab",
        "orientation": "-90;flip",
        "uuid": V4,
    }
    first = write(tmp_path, ramp_image(), image_metadata=meta)
    x = XISF(str(first))
    second = tmp_path / "second.xisf"
    XISF.write(str(second), x.read_image(0), image_metadata=x.get_images_metadata()[0])
    image = written_image(second)
    assert {k: image.get(k) for k in meta} == meta
