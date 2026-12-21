"""Tests of FITSKeyword elements (spec 11.6.1).

A FITSKeyword has mandatory name, value and comment attributes; value is empty
for HISTORY and COMMENT, which have none. The name follows the FITS standard:
at most 8 characters among 0-9, A-Z, underscore and hyphen, not space-padded.

An encoder shall generate only valid units (spec 7), so writing an invalid
keyword raises. A decoder keeps the rest of the unit accessible (spec 7), so
reading one warns and recovers.
"""

import warnings

import pytest

from xisf import XISF, XISFError, XISFWarning

from .conftest import sample_image, write_image


def write_keywords(tmp_path, keywords):
    path = tmp_path / "kw.xisf"
    XISF.write(str(path), sample_image(), "test", {"FITSKeywords": keywords})
    return path


def read_keywords(path):
    return XISF(str(path)).get_images_metadata()[0]["FITSKeywords"]


def hand_built(tmp_path, *elements):
    return write_image(tmp_path / "kw.xisf", sample_image(), "embedded", children="".join(elements))


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def test_keywords_round_trip(tmp_path):
    """Every permitted character, repeated keywords, and the HISTORY and
    COMMENT entries astropy produces, which carry no value and do not warn.
    Values and comments are XML text, so a number is converted, not refused."""
    keywords = {
        "EXPTIME": [{"value": "300", "comment": "seconds"}],
        "A_B-1234": [{"value": 7, "comment": 1.5}],
        "HISTORY": [{"comment": "Calibrated"}, {"comment": "Stacked"}],
        "COMMENT": [{"comment": "made by a test"}],
    }
    back = read_keywords(write_keywords(tmp_path, keywords))
    assert back == {
        "EXPTIME": [{"value": "300", "comment": "seconds"}],
        "A_B-1234": [{"value": "7", "comment": "1.5"}],
        "HISTORY": [{"value": "", "comment": "Calibrated"}, {"value": "", "comment": "Stacked"}],
        "COMMENT": [{"value": "", "comment": "made by a test"}],
    }


@pytest.mark.parametrize("name", ["exptime", "TOO_LONG_", "NAXIS 1", "EXPTIME ", "", "ÉXPT"])
def test_invalid_keyword_name_is_refused(tmp_path, name):
    with pytest.raises(XISFError, match="11.6.1"):
        write_keywords(tmp_path, {name: [{"value": "1", "comment": "c"}]})


@pytest.mark.parametrize(
    "entry,missing,expected",
    [
        ({"value": "300"}, "comment", {"value": "300", "comment": ""}),
        ({"comment": "s"}, "value", {"value": "", "comment": "s"}),
    ],
)
def test_missing_attribute_warns_and_defaults(tmp_path, entry, missing, expected):
    """Regression test: a missing value or comment raised KeyError."""
    with pytest.warns(XISFWarning, match=f"no {missing} attribute"):
        path = write_keywords(tmp_path, {"EXPTIME": [entry]})
    assert read_keywords(path)["EXPTIME"] == [expected]


def test_entry_that_is_not_a_dict_is_reported(tmp_path):
    with pytest.warns(XISFWarning):
        write_keywords(tmp_path, {"EXPTIME": ["300"]})


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected", [("exptime", "EXPTIME"), ("exp time", "EXP_TIME"), ("x" * 20, "X" * 8)]
)
def test_malformed_name_is_repaired(tmp_path, name, expected):
    path = hand_built(tmp_path, f'<FITSKeyword name="{name}" value="1" comment="c"/>')
    with pytest.warns(XISFWarning, match="11.6.1"):
        keywords = read_keywords(path)
    assert keywords == {expected: [{"value": "1", "comment": "c"}]}


def test_name_without_a_usable_character_is_kept_under_a_placeholder(tmp_path):
    path = hand_built(tmp_path, '<FITSKeyword name="!!" value="1" comment="c"/>')
    with pytest.warns(XISFWarning, match="11.6.1"):
        keywords = read_keywords(path)
    assert list(keywords.values()) == [[{"value": "1", "comment": "c"}]]


def test_missing_attributes_are_recovered_from(tmp_path):
    """One bad keyword does not make the unit unreadable (spec 7)."""
    path = hand_built(
        tmp_path,
        '<FITSKeyword name="EXPTIME" value="300"/>',
        '<FITSKeyword name="EXPTIME" comment="second"/>',
        '<FITSKeyword value="1" comment="no name"/>',
        '<FITSKeyword name="HISTORY" comment="Processed"/>',
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        keywords = read_keywords(path)
    messages = [str(w.message) for w in caught]
    # missing comment, missing value and missing name; HISTORY needs no value
    assert len(messages) == 3, messages
    assert keywords["EXPTIME"] == [
        {"value": "300", "comment": ""},
        {"value": "", "comment": "second"},
    ]
    assert keywords["HISTORY"] == [{"value": "", "comment": "Processed"}]
