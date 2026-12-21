"""Tests of data block checksums.

Relevant spec sections:

  7.2     a baseline decoder shall verify SHA-1, SHA-256 and SHA-512
  10.5    checksum="algorithm:digest", on the element that serializes the block,
          for the decoded binary data; a failed block shall not be available
  10.6.1  the digest of a compressed block is for the compressed data, which
          shall not be decompressed if verification fails
  11.2    the XISF:ChecksumAlgorithms property
"""

import hashlib
import zlib

import numpy as np
import pytest

from xisf import XISF, XISFError, XISFWarning

from .conftest import (
    CODECS,
    METADATA,
    attached_block,
    encode,
    find_element,
    property_element,
    ramp_image,
    read_header,
    sample_image,
    write_image,
    write_monolithic,
)

IM = sample_image(channels=1, dtype=np.uint8)
RAW = IM.tobytes()  # a single channel is the same in either storage model


def checksum(data, algorithm="sha-1"):
    name = algorithm.replace("-", "_").replace("sha_", "sha")
    return f"{algorithm}:{hashlib.new(name, data).hexdigest()}"


def image_file(tmp_path, digest, name="t.xisf", **kwargs):
    return write_image(tmp_path / name, IM, extra=f' checksum="{digest}"', **kwargs)


def corrupt(path, at=0):
    """Flip a byte of the attached image block, in a copy of the file."""
    pos, _ = attached_block(path)
    raw = bytearray(path.read_bytes())
    raw[pos + at] ^= 0xFF
    out = path.with_name("corrupt-" + path.name)
    out.write_bytes(bytes(raw))
    return str(out)


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "digest",
    [
        checksum(RAW, "sha-1"),
        checksum(RAW, "sha-256"),
        checksum(RAW, "sha-512"),
        checksum(RAW, "sha3-256"),
        checksum(RAW, "sha3-512"),
        # Table 9 alternate spellings, and an uppercase digest
        "sha1:" + hashlib.sha1(RAW).hexdigest(),
        "sha256:" + hashlib.sha256(RAW).hexdigest(),
        "sha-1:" + hashlib.sha1(RAW).hexdigest().upper(),
    ],
)
def test_valid_checksum_is_accepted(tmp_path, digest):
    x = XISF(str(image_file(tmp_path, digest)))
    assert x.get_images_metadata()[0]["checksum"] == digest
    np.testing.assert_array_equal(x.read_image(0), IM)


def test_mismatch_is_fatal_unless_opted_out(tmp_path):
    """A failed block shall not be available (10.5); verify_checksums=False
    downgrades that to a warning for an uncompressed block."""
    path = str(image_file(tmp_path, checksum(b"wrong")))
    with pytest.raises(XISFError, match="fails checksum verification"):
        XISF(path).read_image(0)
    with pytest.warns(XISFWarning, match="fails checksum verification"):
        back = XISF(path, verify_checksums=False).read_image(0)
    np.testing.assert_array_equal(back, IM)


def test_verify_checksums_must_be_bool(tmp_path):
    with pytest.raises(XISFError, match="verify_checksums"):
        XISF(str(write_image(tmp_path / "t.xisf", IM)), verify_checksums="yes")


@pytest.mark.parametrize(
    "digest,match",
    [
        ("sha-1", "checksum"),
        (":abc", "checksum"),
        ("sha-1:", "checksum"),
        ("md5:d41d8cd98f00b204e9800998ecf8427e", "unknown checksum algorithm"),
    ],
)
def test_malformed_checksum_is_reported(tmp_path, digest, match):
    with pytest.raises(XISFError, match=match):
        XISF(str(image_file(tmp_path, digest))).read_image(0)


@pytest.mark.parametrize("location", ["inline", "embedded"])
def test_digest_is_over_the_decoded_data(tmp_path, location):
    """Not over the Base64 text that serializes it (10.5)."""
    text = encode(RAW).encode()
    path = image_file(tmp_path, checksum(text), location=location)
    with pytest.raises(XISFError, match="fails checksum verification"):
        XISF(str(path)).read_image(0)


def test_checksum_on_the_embedded_data_element_is_not_a_checksum(tmp_path):
    """10.5 puts the checksum on the element that serializes the block, the
    Image; only compression moves to the child Data element (10.6)."""
    path = write_image(
        tmp_path / "t.xisf", IM, "embedded",
        extra=f' checksum="{checksum(RAW)}"',  # verified
    )
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), IM)

    text = encode(RAW)
    body = (
        '<Image geometry="6:4:1" sampleFormat="UInt8" colorSpace="Gray" location="embedded">'
        f'<Data encoding="base64" checksum="{checksum(b"wrong")}">{text}</Data></Image>'
    )
    path = tmp_path / "child.xisf"
    write_monolithic(path, METADATA + body)
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), IM)


def test_embedded_compressed_digest_is_over_the_compressed_data(tmp_path):
    compressed = zlib.compress(RAW)
    ok = image_file(tmp_path, checksum(compressed), "ok.xisf", location="embedded", codec="zlib")
    np.testing.assert_array_equal(XISF(str(ok)).read_image(0), IM)

    wrong = image_file(tmp_path, checksum(RAW), "bad.xisf", location="embedded", codec="zlib")
    with pytest.raises(XISFError, match="fails checksum verification"):
        XISF(str(wrong)).read_image(0)


def test_property_data_block_is_verified(make_file):
    vec = np.array([1.5, 2.5, 3.5, 4.5])
    good = property_element("V", "F64Vector", vec, extra=f' checksum="{checksum(vec.tobytes())}"')
    meta = XISF(str(make_file(f"<Metadata>{good}</Metadata>"))).get_file_metadata()
    np.testing.assert_array_equal(meta["V"]["value"], vec)

    bad = good.replace(checksum(vec.tobytes()), checksum(b"nope"))
    with pytest.raises(XISFError, match="fails checksum verification"):
        XISF(str(make_file(f"<Metadata>{bad}</Metadata>", name="bad.xisf"))).get_file_metadata()


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "requested,algorithm",
    [("default", "sha-1"), (True, "sha-1"), ("sha1", "sha-1"), ("sha-256", "sha-256"),
     ("sha-512", "sha-512"), ("sha3-256", "sha3-256"), ("sha3-512", "sha3-512")],
)
def test_writer_checksums_the_serialized_block(tmp_path, requested, algorithm):
    """Alternate spellings are normalized, and the algorithm is listed in
    XISF:ChecksumAlgorithms (11.2)."""
    im = ramp_image()
    path = tmp_path / "w.xisf"
    kwargs = {} if requested == "default" else {"checksum": requested}
    XISF.write(str(path), im, "t", **kwargs)

    _, block = attached_block(path)
    assert find_element(read_header(path), "Image").get("checksum") == checksum(block, algorithm)
    x = XISF(str(path))
    assert x.get_file_metadata()["XISF:ChecksumAlgorithms"]["value"] == algorithm
    np.testing.assert_array_equal(x.read_image(0), im)


@pytest.mark.parametrize("off", [False, None])
def test_writer_can_omit_checksums(tmp_path, off):
    path = tmp_path / "w.xisf"
    XISF.write(str(path), IM, "t", checksum=off)
    header = path.read_bytes()[:4096]
    assert b"checksum" not in header and b"XISF:ChecksumAlgorithms" not in header


@pytest.mark.parametrize("bad,match", [("md5", "unknown checksum algorithm"), (3, "checksum must be")])
def test_writer_refuses_an_invalid_algorithm(tmp_path, bad, match):
    with pytest.raises(XISFError, match=match):
        XISF.write(str(tmp_path / "w.xisf"), IM, "t", checksum=bad)


def test_altered_attached_block_is_detected(tmp_path):
    path = tmp_path / "w.xisf"
    XISF.write(str(path), ramp_image(), "t")
    with pytest.raises(XISFError, match="fails checksum verification"):
        XISF(corrupt(path)).read_image(0)


@pytest.mark.parametrize("codec", CODECS)
def test_compressed_block_is_verified_before_decompression(tmp_path, codec):
    """The digest is over the compressed bytes (10.6.1), and a mismatch is fatal
    whatever verify_checksums says: lz4 and zstd decompress altered data into
    silently wrong pixels, and zlib raises an unrelated codec error."""
    im = ramp_image()
    path = tmp_path / f"{codec}.xisf"
    XISF.write(str(path), im, "t", codec=codec, checksum="sha-256")
    _, block = attached_block(path)
    assert find_element(read_header(path), "Image").get("compression"), "not compressed"
    assert find_element(read_header(path), "Image").get("checksum") == checksum(block, "sha-256")
    np.testing.assert_array_equal(XISF(str(path)).read_image(0), im)

    with pytest.raises(XISFError, match="fails checksum verification") as exc:
        XISF(corrupt(path, at=4), verify_checksums=False).read_image(0)
    assert "verify_checksums=False" in str(exc.value)


def test_every_data_block_is_checksummed(tmp_path):
    """A property large enough to be attached gets its own checksum too."""
    big = np.arange(4000, dtype=np.float64)
    path = tmp_path / "w.xisf"
    XISF.write(
        str(path), IM, "t",
        image_metadata={"XISFProperties": {"Big": {"id": "Big", "type": "F64Vector", "value": big}}},
    )
    prop = find_element(read_header(path), "Property", id="Big")
    assert prop.get("location").startswith("attachment") and prop.get("checksum")
    value = XISF(str(path)).get_images_metadata()[0]["XISFProperties"]["Big"]["value"]
    np.testing.assert_array_equal(value, big)
