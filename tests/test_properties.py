"""Tests of XISF properties, read from hand-built files and written by XISF.write().

Relevant spec sections:

  7         unrecognized attributes are ignored; the rest of the unit stays accessible
  8.3.4     Boolean is true or false; decoders shall also accept 1 and 0
  8.4.1     a property id is unique for the object it is associated with
  8.4.4.5/6 the vector and matrix type tables, with their alternate names
  11.1.4-9  which attributes each property type shall or shall not carry
"""

import numpy as np
import pytest

from xisf import XISF, XISFError, XISFWarning

from .conftest import (
    CODECS,
    compress,
    find_element,
    property_element,
    read_header,
    sample_image,
    write_image,
)

# Element type of every name of Tables 7 (vectors) and 8 (matrices), alternate
# names included. ByteArray and ByteMatrix contain the name of a scalar type, so
# they are what goes wrong when a type is classified by its spelling.
ELEMENT_TYPES = {
    "I8": "int8", "UI8": "uint8", "I16": "int16", "UI16": "uint16",
    "I32": "int32", "UI32": "uint32", "I64": "int64", "UI64": "uint64",
    "F32": "float32", "F64": "float64",
}
TYPES = {f"{p}{kind}": (dt, f"{p}{kind}") for p, dt in ELEMENT_TYPES.items()
         for kind in ("Vector", "Matrix")}
TYPES.update({
    # alternate name: (dtype, canonical name)
    "ByteArray": ("uint8", "UI8Vector"), "IVector": ("int32", "I32Vector"),
    "UIVector": ("uint32", "UI32Vector"), "Vector": ("float64", "F64Vector"),
    "ByteMatrix": ("uint8", "UI8Matrix"), "IMatrix": ("int32", "I32Matrix"),
    "UIMatrix": ("uint32", "UI32Matrix"), "Matrix": ("float64", "F64Matrix"),
})


def sample_value(ptype):
    dtype, canonical = TYPES[ptype]
    shape = (2, 3) if canonical.endswith("Matrix") else (6,)
    return np.arange(1, 7, dtype=dtype).reshape(shape)


def image_file(tmp_path, children, extra=""):
    """A file with one image carrying the given property elements."""
    return write_image(tmp_path / "p.xisf", sample_image(), "embedded", extra=extra, children=children)


def image_props(path):
    return XISF(str(path)).get_images_metadata()[0]["XISFProperties"]


def file_props(make_file, elements):
    return XISF(str(make_file(f"<Metadata>{elements}</Metadata>"))).get_file_metadata()


# --------------------------------------------------------------------------
# Scalar, String, TimePoint and Boolean properties
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "element,expected",
    [
        ('type="Int" value="42"', 42),
        ('type="Int16" value="-7"', -7),
        ('type="UInt32" value="4000000000"', 4000000000),
        ('type="Float64" value="-1.25e-3"', -1.25e-3),
        ('type="C64" value="1.5+2.5j"', 1.5 + 2.5j),
        ('type="TimePoint" value="2026-09-27T20:57:35"', "2026-09-27T20:57:35"),
        # A String may serialize its value directly, without a location
        ('type="String">hello</Property', "hello"),
    ],
)
def test_scalar_properties(tmp_path, element, expected):
    close = "" if element.endswith("</Property") else "/"
    props = image_props(image_file(tmp_path, f'<Property id="P" {element}{close}>'))
    assert props["P"]["value"] == expected
    assert type(props["P"]["value"]) is type(expected)


@pytest.mark.parametrize(
    "text,expected",
    [("true", True), ("FALSE", False), ("True", True), ("1", True), ("0", False),
     # leading and trailing white space is ignored (8.3.5)
     ("  true  ", True), ("\tfalse\n", False)],
)
def test_boolean_serializations(tmp_path, text, expected):
    props = image_props(image_file(tmp_path, f'<Property id="B" type="Boolean" value="{text}"/>'))
    assert props["B"]["value"] is expected


@pytest.mark.parametrize("text", ["yes", "2", "", "0.0"])
def test_malformed_boolean_is_reported(tmp_path, text):
    """An undefined serialization is an error, not a silent False."""
    with pytest.raises(XISFError, match="8.3.4"):
        image_props(image_file(tmp_path, f'<Property id="B" type="Boolean" value="{text}"/>'))


def test_unsupported_property_type_is_reported(tmp_path):
    with pytest.warns(XISFWarning, match="Unsupported Property type Table"):
        props = image_props(image_file(tmp_path, '<Property id="T" type="Table" rows="1"/>'))
    assert "T" not in props


# --------------------------------------------------------------------------
# Writing properties
# --------------------------------------------------------------------------


def test_written_properties_round_trip(tmp_path):
    """Regression test: Booleans were written with str(), as "True", and read
    back as False, since 8.3.4 spells them lowercase."""
    props = {
        "B:T": {"type": "Boolean", "value": True},
        "B:F": {"type": "Boolean", "value": False},
        "I": {"type": "Int32", "value": -3},
        "F": {"type": "Float64", "value": 2.5},
        "S": {"type": "String", "value": "some text"},
        "V": {"type": "F64Vector", "value": np.array([1.5, 2.5, 3.5])},
        "M": {"type": "F32Matrix", "value": np.arange(6, dtype=np.float32).reshape(2, 3)},
    }
    for pid, p in props.items():
        p["id"] = pid
    path = tmp_path / "w.xisf"
    XISF.write(str(path), sample_image(), "t", {"XISFProperties": props})

    header = read_header(path)
    assert find_element(header, "Property", id="B:T").get("value") == "true"
    assert find_element(header, "Property", id="B:F").get("value") == "false"

    back = image_props(path)
    for pid, p in props.items():
        assert back[pid]["type"] == p["type"], pid
        np.testing.assert_array_equal(back[pid]["value"], p["value"], err_msg=pid)
    assert back["B:T"]["value"] is True and back["B:F"]["value"] is False


def test_every_vector_and_matrix_type_is_written(tmp_path):
    """Every name of Tables 7 and 8 is written as a data block, never as a
    value attribute, and an alternate name under its canonical one."""
    props = {t: {"id": t, "type": t, "value": sample_value(t)} for t in TYPES}
    path = tmp_path / "w.xisf"
    XISF.write(str(path), sample_image(), "t", {"XISFProperties": props})

    header = read_header(path)
    back = image_props(path)
    for t, (dtype, canonical) in TYPES.items():
        element = find_element(header, "Property", id=t)
        assert element.get("type") == canonical and element.get("value") is None, t
        assert element.get("length" if canonical.endswith("Vector") else "rows") is not None, t
        assert back[t]["type"] == canonical, t
        assert back[t]["value"].dtype == np.dtype(dtype), t
        np.testing.assert_array_equal(back[t]["value"], sample_value(t), err_msg=t)


# --------------------------------------------------------------------------
# Reading vectors and matrices
# --------------------------------------------------------------------------


def test_every_vector_and_matrix_type_is_read(make_file):
    """Every name of Tables 7 and 8 is read with the dtype of its element type."""
    elements = "".join(property_element(t, t, sample_value(t)) for t in TYPES)
    props = file_props(make_file, elements)
    for t, (dtype, canonical) in TYPES.items():
        assert props[t]["value"].dtype == np.dtype(dtype), t
        np.testing.assert_array_equal(props[t]["value"], sample_value(t), err_msg=t)
        if canonical.endswith("Matrix"):
            assert (props[t]["rows"], props[t]["columns"]) == (2, 3), t
        else:
            assert props[t]["length"] == 6, t


@pytest.mark.parametrize("ptype", ["Vector64", "MyMatrix", "Int8", "String"])
def test_names_outside_the_tables_are_not_vectors_or_matrices(ptype):
    assert XISF._is_vector_or_matrix(ptype) is False


@pytest.mark.parametrize("ptype", ["I128Vector", "C128Matrix"])
def test_128_bit_types_are_unimplemented(make_file, ptype):
    """They are optional in the tables, and numpy has no dtype for them."""
    with pytest.raises(NotImplementedError, match=f"data type {ptype} not implemented"):
        arr = np.zeros((1, 2) if ptype.endswith("Matrix") else 2)  # 16 bytes
        file_props(make_file, property_element("P", ptype, arr))


@pytest.mark.parametrize(
    "kind,codec,location,encoding,shuffle",
    [
        ("Vector", None, "embedded", "hex", False),
        ("Matrix", "zlib", "inline", "base64", True),
        ("Vector", "lz4", "embedded", "base64", False),
        ("Matrix", "lz4hc", "embedded", "hex", True),
        ("Vector", "zstd", "inline", "base64", True),
    ],
)
def test_vector_and_matrix_data_blocks(make_file, kind, codec, location, encoding, shuffle):
    # The values are chosen so that the hex text has a-f digits
    arr = np.array([1.5, -2.5, 3.25, 4.0, 5.5, 6.75, 7.0, 8.25])
    arr = arr.reshape(4, 2) if kind == "Matrix" else arr
    element = property_element(
        "P", f"F64{kind}", arr, location, encoding, codec, item_size=8 if shuffle else None
    )
    value = file_props(make_file, element)["P"]["value"]
    assert value.dtype == np.float64
    np.testing.assert_array_equal(value, arr)


@pytest.mark.parametrize("codec", [None, CODECS[0]])
def test_attached_vector_property(make_file, codec):
    """write() attaches a vector over XISF:MaxInlineBlockSize."""
    big = np.arange(4000, dtype=np.float64)
    data, compression = compress(big.tobytes(), codec)
    attrs = f' id="P" type="F64Vector" length="{big.size}"' + (
        f' compression="{compression}"' if compression else ""
    )
    path = make_file(
        lambda offset: f'<Metadata><Property{attrs} location="attachment:{offset}:{len(data)}"/></Metadata>',
        attached=data,
    )
    np.testing.assert_array_equal(XISF(str(path)).get_file_metadata()["P"]["value"], big)


# --------------------------------------------------------------------------
# Forbidden, missing and malformed attributes
# --------------------------------------------------------------------------


def test_forbidden_value_attribute_is_ignored(tmp_path, make_file):
    """11.1.8/9: a vector or matrix shall not have a value attribute, and an
    unrecognized attribute shall not change how it is decoded (7).

    Regression test: any value attribute replaced the vector with
    ast.literal_eval(value), and a non-literal one raised at open time.
    """
    vec = np.array([1.0, 2.0, 3.0])
    element = property_element("V", "F64Vector", vec, "embedded", extra=' value="SOME GARBAGE"')
    with pytest.warns(XISFWarning, match="forbidden value attribute"):
        x = XISF(str(image_file(tmp_path, element)))
    np.testing.assert_array_equal(x.get_images_metadata()[0]["XISFProperties"]["V"]["value"], vec)
    # the rest of the unit stays accessible
    np.testing.assert_array_equal(x.read_image(0), sample_image())

    mat = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    element = property_element("M", "ByteMatrix", mat, extra=' value="1.5"')
    with pytest.warns(XISFWarning, match="forbidden value attribute"):
        props = file_props(make_file, element)
    assert isinstance(props["M"]["rows"], int)
    np.testing.assert_array_equal(props["M"]["value"], mat)


@pytest.mark.parametrize(
    "element,match",
    [
        ('type="F64Vector" location="inline:base64">AAAA</Property>', r"'length'.*11\.1\.8"),
        ('type="F64Vector" length="4"/>', r"'location'.*11\.1\.8"),
        ('type="F64Matrix" rows="2" location="inline:base64">AAAA</Property>', r"'columns'.*11\.1\.9"),
        ('type="F64Vector" length="four" location="inline:base64">AAAA</Property>',
         "malformed 'length'.*not an integer"),
        ('type="F64Matrix" rows="x" columns="2" location="inline:base64">AAAA</Property>',
         "malformed 'rows'.*not an integer"),
    ],
)
def test_missing_or_malformed_mandatory_attribute(tmp_path, element, match):
    """Regression test: these surfaced as a bare KeyError or ValueError that
    named neither the property nor the attribute."""
    with pytest.raises(XISFError, match=match) as exc:
        XISF(str(image_file(tmp_path, f'<Property id="P:Bad" {element}')))
    assert "P:Bad" in str(exc.value)


# --------------------------------------------------------------------------
# Duplicate property identifiers (spec 8.4.1)
# --------------------------------------------------------------------------

DUPLICATES = '<Property id="P:Dup" type="Int" value="1"/><Property id="P:Dup" type="Int" value="2"/>'


@pytest.mark.parametrize(
    "where,owner",
    [("image", "in image <unknown>"), ("named image", "in image MyLight"), ("unit", "in the XISF unit")],
)
def test_duplicate_property_id_warns_and_keeps_the_last(tmp_path, where, owner):
    """8.4.1 says what a file must do, not what a decoder does with one that
    does not, so the collision is reported rather than dropping a value."""
    if where == "unit":
        path = write_image(tmp_path / "p.xisf", sample_image(), metadata=f"<Metadata>{DUPLICATES}</Metadata>")
    else:
        path = image_file(tmp_path, DUPLICATES, extra=' id="MyLight"' if where == "named image" else "")

    with pytest.warns(XISFWarning, match=f"more than one property with id 'P:Dup' {owner}"):
        x = XISF(str(path))
    props = x.get_file_metadata() if where == "unit" else x.get_images_metadata()[0]["XISFProperties"]
    assert props["P:Dup"]["value"] == 2


def test_same_property_id_on_different_objects_is_fine(tmp_path):
    """Uniqueness is scoped to the associated object, so this does not warn."""
    path = write_image(
        tmp_path / "p.xisf", sample_image(), "embedded",
        metadata='<Metadata><Property id="P" type="Int" value="99"/></Metadata>',
        children='<Property id="P" type="Int" value="1"/>',
    )
    x = XISF(str(path))
    assert x.get_file_metadata()["P"]["value"] == 99
    assert x.get_images_metadata()[0]["XISFProperties"]["P"]["value"] == 1
