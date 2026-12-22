"""Tests of compressed data blocks divided into subblocks.

Spec 10.6 and 10.6.1 (Revision 2): each subblock is compressed independently
and decompresses to exactly its uncompressed length, except that a subblock
whose compressed and uncompressed lengths are equal stores its data unmodified.
Byte shuffling applies to the whole block, before its division into subblocks.
"""

import hashlib
import zlib

import lz4.block
import numpy as np
import pytest
import zstandard

from xisf import XISF, XISFError

from .conftest import (
    CODECS,
    COMPRESSORS,
    METADATA,
    attr_string,
    block_element,
    image_attrs,
    noisy_image,
    planar_bytes,
    write_image,
    write_monolithic,
)

ITEM = 4  # item size of a shuffled Float32 block


def split(block, n):
    """Divide a block into n contiguous subblocks of (nearly) equal length."""
    bounds = np.linspace(0, len(block), n + 1).astype(int)
    return [block[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def compress_each(pieces, codec, keep_uncompressed=True):
    """Compress each subblock as an encoder does: (stored, [(c, u), ...]).

    With keep_uncompressed, a subblock that compression would not shorten is
    stored unmodified, as 10.6.1 requires.
    """
    stored = []
    for piece in pieces:
        compressed = COMPRESSORS[codec](piece)
        keep = keep_uncompressed and len(compressed) >= len(piece)
        stored.append(piece if keep else compressed)
    return stored, [(len(s), len(p)) for s, p in zip(stored, pieces)]


def image_file(path, im, codec, stored, lengths, location="attachment",
               item_size=None, size=None, extra=""):
    """A file whose image block is the concatenation of `stored`."""
    size = im.nbytes if size is None else size
    compression = f"{codec}+sh:{size}:{item_size}" if item_size else f"{codec}:{size}"
    subblocks = ":".join(f"{c},{u}" for c, u in lengths)
    data = b"".join(stored)

    def body(offset):
        return METADATA + block_element(
            "Image", image_attrs(im) + extra, data, location, offset=offset,
            compression=compression, subblocks=subblocks,
        )

    write_monolithic(path, body, attached=data if location == "attachment" else b"")
    return str(path)


def read(path):
    return XISF(path).read_image(0)


# --------------------------------------------------------------------------
# Valid blocks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec,location", list(zip(CODECS, ["attachment", "embedded", "inline", "attachment"]))
)
def test_mixed_subblocks_with_byte_shuffling(tmp_path, codec, location):
    """The least significant byte planes of a shuffled noisy image do not
    compress, so an encoder stores them unmodified next to compressed ones."""
    im = noisy_image()
    stored, lengths = compress_each(split(XISF._shuffle(planar_bytes(im), ITEM), 8), codec)
    assert any(c == u for c, u in lengths) and any(c < u for c, u in lengths)
    path = image_file(tmp_path / "t.xisf", im, codec, stored, lengths, location, ITEM)

    x = XISF(path)
    if location != "embedded":  # there it belongs to the child Data element
        assert x.get_images_metadata()[0]["subblocks"] == lengths
    np.testing.assert_array_equal(x.read_image(0), im)


@pytest.mark.parametrize("codec", ["zlib", "lz4"])
def test_subblock_longer_than_its_data_is_decompressed(tmp_path, codec):
    """Encoders that compress every subblock make expanded ones from random
    data, and those shall be decompressed (10.6.1)."""
    im = np.random.default_rng(4).integers(0, 256, (48, 64, 1), dtype=np.uint8)
    stored, lengths = compress_each(split(planar_bytes(im), 2), codec, keep_uncompressed=False)
    assert all(c > u for c, u in lengths)
    np.testing.assert_array_equal(read(image_file(tmp_path / "t.xisf", im, codec, stored, lengths)), im)


def test_block_without_subblocks_attribute_is_a_single_subblock(tmp_path):
    """A compressed block as long as its uncompressed size is stored unmodified."""
    im = noisy_image()
    raw = planar_bytes(im)
    path = tmp_path / "t.xisf"
    write_monolithic(
        path,
        lambda offset: METADATA + block_element(
            "Image", image_attrs(im), raw, "attachment", offset=offset,
            compression=f"zstd:{len(raw)}",
        ),
        attached=raw,
    )
    np.testing.assert_array_equal(read(str(path)), im)


def equal_length_zlib_stream(seed=3):
    """Data whose zlib stream is exactly as long as the data itself."""
    noise = np.random.default_rng(seed).integers(0, 256, 2000, dtype=np.uint8).tobytes()
    for k in range(1, 400):
        data = noise[:1000] + bytes(k) + noise[1000:]
        if len(zlib.compress(data)) == len(data):
            return data, zlib.compress(data)
    raise AssertionError("no equal-length zlib stream found")


def test_legacy_equal_length_zlib_subblock_is_decompressed(tmp_path):
    """Encoders of earlier revisions could write compressed subblocks of equal
    lengths, which are decompressed when that gives exactly the right length."""
    data, compressed = equal_length_zlib_stream()
    im = np.frombuffer(data, dtype=np.uint8).reshape(1, len(data), 1)
    path = image_file(tmp_path / "t.xisf", im, "zlib", [compressed], [(len(data), len(data))])
    np.testing.assert_array_equal(read(path), im)


def test_short_uncompressed_subblock_that_is_valid_lz4_is_copied(tmp_path):
    """LZ4 has no integrity check, so a short uncompressed subblock can be a
    valid LZ4 stream of its own length decoding to other bytes. PixInsight
    stores every subblock under 64 bytes uncompressed, so this happens."""
    tail = bytes.fromhex("000000aa000000003300000000c2")
    assert lz4.block.decompress(tail, uncompressed_size=len(tail)) != tail
    head = bytes(range(256)) * 16
    im = np.frombuffer(head + tail, dtype=np.uint8).reshape(1, -1, 1)
    stored = [COMPRESSORS["lz4"](head), tail]
    lengths = [(len(stored[0]), len(head)), (len(tail), len(tail))]
    np.testing.assert_array_equal(read(image_file(tmp_path / "t.xisf", im, "lz4", stored, lengths)), im)


def test_checksum_covers_the_block_as_stored(tmp_path):
    """Including its uncompressed subblocks (10.6.1)."""
    im = noisy_image()
    stored, lengths = compress_each(split(XISF._shuffle(planar_bytes(im), ITEM), 8), "zstd")
    digest = f' checksum="sha1:{hashlib.sha1(b"".join(stored)).hexdigest()}"'
    path = image_file(tmp_path / "ok.xisf", im, "zstd", stored, lengths, item_size=ITEM, extra=digest)
    np.testing.assert_array_equal(read(path), im)

    i = next(i for i, (c, u) in enumerate(lengths) if c == u)
    stored[i] = bytes([stored[i][0] ^ 0xFF]) + stored[i][1:]
    path = image_file(tmp_path / "bad.xisf", im, "zstd", stored, lengths, item_size=ITEM, extra=digest)
    with pytest.raises(XISFError, match="checksum"):
        read(path)


# --------------------------------------------------------------------------
# Invalid blocks
# --------------------------------------------------------------------------

PIECES = split(planar_bytes(noisy_image(channels=1)), 2)


def two_subblocks(codec, first, second):
    """`first` compressed, then `second` as given, both declared with the
    uncompressed lengths of the real image data."""
    stored = [COMPRESSORS[codec](first), second]
    return stored, [(len(stored[0]), len(PIECES[0])), (len(stored[1]), len(PIECES[1]))]


INVALID = {
    # A subblock shall decompress to exactly its uncompressed length
    "zlib short": ("zlib", lambda c: COMPRESSORS[c](PIECES[1][:-64]), "subblock 2 of 2"),
    "lz4 short": ("lz4", lambda c: COMPRESSORS[c](PIECES[1][:-64]), "subblock 2 of 2"),
    "zstd short": ("zstd", lambda c: COMPRESSORS[c](PIECES[1][:-64]), "subblock 2 of 2"),
    "lz4hc long": ("lz4hc", lambda c: COMPRESSORS[c](PIECES[1] + bytes(64)), "subblock 2 of 2"),
    # zlib stops inflating just past the expected length
    "zlib bomb": ("zlib", lambda c: zlib.compress(bytes(64 << 20)), "subblock 2 of 2 decompresses to"),
    # and a zstd frame is checked before anything is allocated for it
    "zstd content size": (
        "zstd",
        lambda c: zstandard.ZstdCompressor().compress(b"")[:4] + bytes([0xE0])
        + (1 << 40).to_bytes(8, "little") + bytes(3),
        "declares a content size",
    ),
    "zlib truncated": ("zlib", lambda c: COMPRESSORS[c](PIECES[1])[:-8], "subblock 2 of 2"),
    "undecodable": ("zlib", lambda c: b"not zlib data", "cannot be decompressed"),
}


@pytest.mark.parametrize("case", INVALID.values(), ids=INVALID.keys())
def test_invalid_subblock_is_reported(tmp_path, case):
    codec, second, match = case
    im = noisy_image(channels=1)
    stored, lengths = two_subblocks(codec, PIECES[0], second(codec))
    with pytest.raises(XISFError, match=match):
        read(image_file(tmp_path / "t.xisf", im, codec, stored, lengths))


@pytest.mark.parametrize("which", ["compressed", "uncompressed"])
def test_subblock_lengths_must_add_up(tmp_path, which):
    im = noisy_image(channels=1)
    stored, lengths = compress_each(PIECES, "zstd")
    kwargs = {}
    if which == "compressed":
        lengths[0] = (lengths[0][0] + 1, lengths[0][1])
    else:
        kwargs["size"] = im.nbytes + 4
    with pytest.raises(XISFError, match=f"bytes of {which} data"):
        read(image_file(tmp_path / "t.xisf", im, "zstd", stored, lengths, **kwargs))


@pytest.mark.parametrize("bad", ["10", "10,20,30", "a,b", "0,10", "10,20:"])
def test_malformed_subblocks_attribute_is_reported(tmp_path, bad):
    im = noisy_image(channels=1)
    stored, lengths = compress_each(PIECES, "zlib")
    path = tmp_path / "t.xisf"
    write_monolithic(
        path,
        METADATA + block_element(
            "Image", image_attrs(im), b"".join(stored),
            compression=f"zlib:{im.nbytes}", subblocks=bad,
        ),
    )
    with pytest.raises(XISFError, match="subblock"):
        XISF(str(path))


# --------------------------------------------------------------------------
# Property data blocks
# --------------------------------------------------------------------------


def test_attached_vector_property_with_subblocks(tmp_path):
    vec = np.random.default_rng(6).standard_normal(500)
    stored, lengths = compress_each(split(XISF._shuffle(vec.tobytes(), 8), 4), "zstd")
    assert any(c == u for c, u in lengths) and any(c < u for c, u in lengths)
    block = b"".join(stored)
    attrs = attr_string(
        id="V", type="F64Vector", length=vec.size, compression=f"zstd+sh:{vec.nbytes}:8",
        subblocks=":".join(f"{c},{u}" for c, u in lengths),
    )
    path = tmp_path / "t.xisf"
    write_monolithic(
        path,
        lambda offset: f'<Metadata><Property{attrs} location="attachment:{offset}:{len(block)}"/></Metadata>',
        attached=block,
    )
    np.testing.assert_array_equal(XISF(str(path)).get_file_metadata()["V"]["value"], vec)


def test_embedded_string_property_with_subblocks(tmp_path):
    """The last subblock is stored uncompressed although it compresses, as an
    encoder may do for subblocks too short to be worth compressing."""
    text = "".join(chr(0x41 + i % 26) for i in range(3000)) + "end"
    pieces = split(text.encode(), 3)
    stored = [zlib.compress(pieces[0]), zlib.compress(pieces[1]), pieces[2]]
    lengths = [(len(s), len(p)) for s, p in zip(stored, pieces)]
    prop = block_element(
        "Property", ' id="S" type="String"', b"".join(stored), "embedded",
        compression=f"zlib:{len(text)}", subblocks=":".join(f"{c},{u}" for c, u in lengths),
    )
    path = tmp_path / "t.xisf"
    write_monolithic(path, f"<Metadata>{prop}</Metadata>")
    assert XISF(str(path)).get_file_metadata()["S"]["value"] == text


# --------------------------------------------------------------------------
# Parallel decompression
# --------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [None, 1, 3, 64])
@pytest.mark.parametrize("codec", CODECS)
def test_parallel_decompression_round_trips(tmp_path, codec, threads):
    """Subblocks are decompressed concurrently and concatenated in storage order."""
    im = noisy_image()
    raw = XISF._shuffle(planar_bytes(im), ITEM)
    stored, lengths = compress_each(split(raw, 9), codec)
    path = image_file(tmp_path / "t.xisf", im, codec, stored, lengths, item_size=ITEM)
    np.testing.assert_array_equal(XISF(path, threads=threads).read_image(0), im)


@pytest.mark.parametrize("threads", [None, 1, 4])
def test_parallel_decompression_reports_the_first_invalid_subblock(tmp_path, threads):
    im = noisy_image(channels=1)
    pieces = split(planar_bytes(im), 4)
    stored, lengths = compress_each(pieces, "zlib")
    for i in (1, 3):
        stored[i] = b"not zlib data"
        lengths[i] = (len(stored[i]), lengths[i][1])
    path = image_file(tmp_path / "t.xisf", im, "zlib", stored, lengths)
    with pytest.raises(XISFError, match="subblock 2 of 4 cannot be decompressed"):
        XISF(path, threads=threads).read_image(0)


@pytest.mark.parametrize("threads", [0, -2, 1.5, True, "4"])
def test_invalid_threads_is_refused(tmp_path, threads):
    path = write_image(tmp_path / "t.xisf", noisy_image())
    with pytest.raises(XISFError, match="threads must be a positive integer"):
        XISF(str(path), threads=threads)
