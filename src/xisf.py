# coding: utf-8

"""
XISF Encoder/Decoder (see https://pixinsight.com/xisf/).

This implementation is not endorsed nor related with PixInsight development team.

Copyright (C) 2021-2026 Sergio Díaz, sergiodiaz.eu

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the
Free Software Foundation, version 3 of the License.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
more details.

You should have received a copy of the GNU General Public License along with
this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from importlib.metadata import version
__version__ = version(__name__)

import hashlib
import platform
import re
import xml.etree.ElementTree as ET
import numpy as np
import lz4.block  # https://python-lz4.readthedocs.io/en/stable/lz4.block.html
import zlib  # https://docs.python.org/3/library/zlib.html
import zstandard  # https://python-zstandard.readthedocs.io/en/stable/
import base64
import sys
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import ast
import uuid as uuid_lib


class XISFWarning(UserWarning):
    """Warning category for XISF files that deviate from the specification or
    contain constructs this implementation cannot handle."""


class XISFError(ValueError):
    """Raised when a XISF file omits an attribute that the XISF 1.0 specification
    declares mandatory, leaving the decoder with no way to continue.

    This subclasses ValueError so that callers who already catch malformed-input
    errors around XISF keep working.
    """


class XISF:
    """Implements an baseline XISF Decoder and a simple baseline Encoder.
    It parses metadata from Image and Metadata XISF core elements. Image data is returned as a numpy ndarray
    (using the "channels-last" convention by default).

    What's supported:
    - Monolithic XISF files only
        - XISF data blocks with attachment, inline or embedded block locations
        - Both pixel storage models (planar and normal), for images of any dimensionality N >= 1
        - Data blocks in both byte orders, little- and big-endian (spec 10.4)
        - UInt8/16/32 and Float32/64 pixel sample formats
        - Grayscale and RGB color spaces
    - Decoding:
        - multiple Image core elements from a monolithic XISF file
        - Support all standard compression codecs defined in this specification for decompression
          (zlib/lz4[hc]/zstd + byte shuffling)
        - Compressed data blocks divided into subblocks (subblocks attribute, spec 10.6),
          including the uncompressed subblocks of spec 10.6.1 (XISF 1.0 Revision 2),
          decompressed in parallel
        - Verification of the SHA-1, SHA-256 and SHA-512 checksums that a baseline
          decoder shall support (spec 7.2), and of the optional SHA3-256 and
          SHA3-512 ones. A compressed block is verified before it is decompressed
          (spec 10.6.1).
    - Encoding:
        - Single image core element with an attached data block
        - Support all standard compression codecs defined in this specification for decompression
          (zlib/lz4[hc]/zstd + byte shuffling)
        - Compressed data blocks divided into subblocks (4 MiB by default, spec 10.6),
          compressed in parallel, with incompressible subblocks stored uncompressed
          (spec 10.6.1). Decoders that do not implement Revision 2 or newer of the
          spec may fail to read them: pass subblock_size=None to write for them.
        - SHA-1 checksums of every data block by default, with any of the five
          algorithms of spec 10.5 available and checksums disableable
    - "Atomic" properties (scalar types, String, TimePoint), Vector and Matrix (e.g. astrometric
      solutions)
    - Metadata and FITSKeyword core elements

    What's not supported (at least by now):
    - Complex and Table properties
    - Any other not explicitly supported core elements (Resolution, Thumbnail, ICCProfile, etc.)

    Usage example:
    ```
    from xisf import XISF
    import matplotlib.pyplot as plt
    xisf = XISF("file.xisf")
    file_meta = xisf.get_file_metadata()
    file_meta
    ims_meta = xisf.get_images_metadata()
    ims_meta
    im_data = xisf.read_image(0)
    plt.imshow(im_data)
    plt.show()
    XISF.write(
        "output.xisf", im_data,
        creator_app="My script v1.0", image_metadata=ims_meta[0], xisf_metadata=file_meta,
        codec='lz4hc', shuffle=True
    )
    ```

    If the file is not huge and it contains only an image (or you're interested just in one of the
    images inside the file), there is a convenience method for reading the data and the metadata:
    ```
    from xisf import XISF
    import matplotlib.pyplot as plt
    im_data = XISF.read("file.xisf")
    plt.imshow(im_data)
    plt.show()
    ```

    The XISF format specification is available at https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html
    """

    # Static attributes
    _creator_app = f"Python {platform.python_version()}"
    _creator_module = f"XISF Python Module v{__version__} github.com/sergio-dr/xisf"
    _signature = b"XISF0100"  # Monolithic
    _headerlength_len = 4
    _reserved_len = 4
    _xml_ns = {"xisf": "http://www.pixinsight.com/xisf"}
    _xisf_attrs = {
        "xmlns": "http://www.pixinsight.com/xisf",
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "version": "1.0",
        "xsi:schemaLocation": "http://www.pixinsight.com/xisf http://pixinsight.com/xisf/xisf-1.0.xsd",
    }
    _compression_def_level = {
        "zlib": 6,  # 0..9, default: 6 as indicated in https://docs.python.org/3/library/zlib.html
        "lz4": 0,  # no other values, as indicated in https://python-lz4.readthedocs.io/en/stable/lz4.block.html
        "lz4hc": 9,  # 1..12, (4-9 recommended), default: 9 as indicated in https://python-lz4.readthedocs.io/en/stable/lz4.block.html
        "zstd": 3,  # 1..22, (3-9 recommended), default: 3 as indicated in https://facebook.github.io/zstd/zstd_manual.html
    }
    # Native level range of each codec, as accepted by the codec libraries.
    # XISF:CompressionLevel is written on the codec-independent 1..100 scale
    # of the spec (11.4.1), onto which this range is mapped linearly by
    # _compression_level_property. lz4 is absent because it has no level.
    _compression_level_range = {
        "zlib": (0, 9),
        "lz4hc": (1, 12),
        "zstd": (1, 22),
    }
    # Compression codecs implemented by the decoder, without the '+sh'
    # modifier. A compression attribute naming any other codec leaves its data
    # block unavailable rather than rejecting the whole XISF unit (spec 7).
    _compression_codecs = ("lz4", "zstd", "zlib")
    _block_alignment_size = 4096
    _max_inline_block_size = 3072

    def __init__(self, fname, verify_checksums=True, threads=None):
        """Opens a XISF file and extract its metadata. To get the metadata and the images, see get_file_metadata(),
        get_images_metadata() and read_image().
        Args:
            fname: filename
            verify_checksums: whether to verify the checksum attribute of data blocks
              that declare one (spec 10.5). Verification happens when the block is
              read, not when the file is opened, and covers image and property
              data blocks alike. When a digest does not match, the block is not
              made available and XISFError is raised; set to False to downgrade
              the failure to an XISFWarning and return the data anyway. Passing
              False does not disable the check that a compressed block is never
              decompressed after a failed verification (spec 10.6.1): a block
              that declares both a compression and a checksum that does not
              match always raises XISFError, because decompressing data known
              to be altered returns wrong pixels without reporting an error.
            threads: number of threads decompressing the subblocks of a compressed
              data block concurrently (spec 10.6), or None (the default) for
              os.cpu_count(). A block without a subblocks attribute is a single
              subblock, and is always decompressed by the calling thread.

        Returns:
            XISF object.
        """
        if not isinstance(verify_checksums, bool):
            raise XISFError(
                f"verify_checksums must be a bool, got"
                f" {type(verify_checksums).__name__}"
            )
        if threads is not None and (
            isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0
        ):
            raise XISFError(f"threads must be a positive integer or None, got {threads!r}")
        self._verify_checksums = verify_checksums
        self._threads = threads
        self._fname = fname
        self._headerlength = None
        self._xisf_header = None
        self._xisf_header_xml = None
        self._images_meta = None
        self._images_xml = None
        self._file_meta = None
        ET.register_namespace("", self._xml_ns["xisf"])

        self._read()

    def _read(self):
        with open(self._fname, "rb") as f:
            # Check XISF signature
            signature = f.read(len(self._signature))
            if signature != self._signature:
                raise ValueError("File doesn't have XISF signature")

            # Get header length
            self._headerlength = int.from_bytes(f.read(self._headerlength_len), byteorder="little")
            # Equivalent:
            # self._headerlength = np.fromfile(f, dtype=np.uint32, count=1)[0]

            # Skip reserved field
            _ = f.read(self._reserved_len)

            # Get XISF (XML) Header
            #   https://github.com/sergio-dr/xisf/issues/6: some files have null padding at the 
            #   end of the header, so we strip it before parsing the XML
            self._xisf_header = f.read(self._headerlength).rstrip(b"\0")
            self._xisf_header_xml = ET.fromstring(self._xisf_header)
        self._analyze_header()

    def _analyze_header(self):
        # Analyze header to get Data Blocks position and length
        self._images_meta = []
        # The XML element of each image, index-aligned with _images_meta, needed to
        # read 'inline' and 'embedded' data blocks, whose contents are in the XML
        self._images_xml = []
        for image in self._xisf_header_xml.findall("xisf:Image", self._xml_ns):
            image_basic_meta = image.attrib

            # Parse and replace geometry and location with tuples,
            # parses and translates sampleFormat to numpy dtypes,
            # and extend with metadata from children entities (FITSKeywords, XISFProperties)

            #   The same FITS keyword can appear multiple times, so we have to
            #   prepare a dict of lists. Each element in the list is a dict
            #   that hold the value and the comment associated with the keyword.
            #   Not as clear as I would like.
            # The spec declares these Image attributes mandatory (section 12.1.1).
            # Checked before FITSKeyword parsing so a malformed Image is reported
            # on its own terms rather than as a missing FITS keyword.
            for attr in ("geometry", "location", "sampleFormat"):
                if attr not in image.attrib:
                    raise XISFError(
                        f"Image {image.attrib.get('id', '<unknown>')} is missing its"
                        f" mandatory '{attr}' attribute (required by the XISF 1.0"
                        f" spec, section 12.1.1)"
                    )

            fits_keywords = {}
            for a in image.findall("xisf:FITSKeyword", self._xml_ns):
                # The name, value and comment attributes are mandatory
                # (section 11.6.1). An encoder must not produce a unit without
                # them, but a decoder must keep the rest of the unit
                # accessible, so a missing one is reported and defaulted here
                # rather than raised.
                name = self._validate_fits_keyword_name(
                    a.attrib.get("name", ""), writing=False
                )
                value = a.attrib.get("value")
                if value is None:
                    if name not in self._fits_keywords_without_value:
                        self._warn_fits_keyword(
                            name,
                            "value",
                            "the value attribute is mandatory, so it is read as"
                            " an empty string",
                        )
                    value = ""
                comment = a.attrib.get("comment")
                if comment is None:
                    self._warn_fits_keyword(
                        name,
                        "comment",
                        "the comment attribute is mandatory, so it is read as an"
                        " empty string",
                    )
                    comment = ""
                fits_keywords.setdefault(name, []).append(
                    {"value": value.strip("'").strip(" "), "comment": comment}
                )

            try:
                image_extended_meta = {
                    "geometry": self._parse_geometry(image.attrib["geometry"]),
                    "location": self._parse_location(image.attrib["location"]),
                    "dtype": self._parse_sampleFormat(
                        image.attrib["sampleFormat"]
                    ),
                    "FITSKeywords": fits_keywords,
                    "XISFProperties": self._collect_properties(
                        image.findall("xisf:Property", self._xml_ns),
                        f"image {image.attrib.get('id', '<unknown>')}",
                    ),
                }

                # Also parses compression attribute if present, converting it to a tuple
                if "compression" in image.attrib:
                    image_extended_meta["compression"] = self._parse_compression(
                        image.attrib["compression"]
                    )
                    # The subblocks attribute can only accompany a compression
                    # attribute (spec 10.6)
                    if "subblocks" in image.attrib:
                        image_extended_meta["subblocks"] = self._parse_subblocks(
                            image.attrib["subblocks"]
                        )
            except NotImplementedError as e:
                # A decoder that finds an object it does not support shall treat
                # that object as unavailable, report it, and keep the rest of the
                # XISF unit accessible (spec 7). The image keeps its slot so that
                # the indices of the images after it do not shift, and read_image
                # reports the failure when this image is requested.
                warnings.warn(
                    f"Image {image.attrib.get('id', '<unknown>')} of {self._fname}"
                    f" is not supported and will be unavailable: {e}",
                    XISFWarning,
                )
                image_extended_meta = {
                    "unavailable": str(e),
                }


            # pixelStorage is optional, and the default for an Image element
            # without it is the planar model (spec 11.5.2). A baseline decoder
            # shall read pixel data in both the planar and normal models
            # (spec 7.2), so it is recorded here for read_image to honor.
            image_extended_meta["pixelStorage"] = image.attrib.get(
                "pixelStorage", "Planar"
            )

            # The byteOrder attribute declares the endianness of the serialized
            # block, and little-endian is assumed when it is absent (spec 10.4).
            # A baseline decoder shall read data blocks in both byte orders
            # (spec 7.2), so it is recorded here for read_image to honor. It
            # applies to the uncompressed data of a compressed block as well.
            image_extended_meta["byteOrder"] = image.attrib.get(
                "byteOrder", "little"
            )

            # Merge basic and extended metadata in a dict
            image_meta = {**image_basic_meta, **image_extended_meta}

            # Append the image metadata to the list
            self._images_meta.append(image_meta)
            self._images_xml.append(image)

        # Analyze header for file metadata
        self._file_meta = {}
        metadata_elems = self._xisf_header_xml.findall("xisf:Metadata", self._xml_ns)
        if not metadata_elems:
            # The XISF 1.0 spec requires a unique Metadata element as a child of
            # the root element, so its absence is a deviation from the spec.
            warnings.warn(
                f"Missing <Metadata> element in XISF header of {self._fname}",
                XISFWarning,
            )
        elif len(metadata_elems) > 1:
            # Only one Metadata element is allowed; ignore any extra ones rather
            # than merging them, which would silently invent conflicting values.
            warnings.warn(
                f"Found {len(metadata_elems)} <Metadata> elements in XISF header of "
                f"{self._fname}; using the first",
                XISFWarning,
            )
        self._file_meta.update(
            self._collect_properties(
                metadata_elems[0] if metadata_elems else [], "the XISF unit"
            )
        )

        # TODO: rest of XISF core elements: Resolution, ICCProfile, Thumbnail, ...

    def _collect_properties(self, property_elems, owner):
        """Map Property elements to a dict keyed by id, warning on duplicates.

        A property identifier must be unique for the object with which the
        property is associated (spec 8.4.1). The specification does not say
        what a decoder must do when a file violates that requirement, so this
        keeps the last occurrence, which is what a dict assignment would do
        anyway, and reports the collision instead of dropping a value silently.

        Properties that cannot be parsed at all are skipped by
        _process_property(), which reports them itself, since a decoder must
        keep the rest of the unit accessible (spec 7). It signals that with a
        false value, which is why this tests for truthiness rather than None.
        """
        properties = {}
        for p in property_elems:
            prop = self._process_property(p)
            if not prop:
                continue
            prop_id = p.attrib["id"]
            if prop_id in properties:
                warnings.warn(
                    f"Found more than one property with id {prop_id!r} in"
                    f" {owner}; a property identifier must be unique for the"
                    f" object with which it is associated (XISF 1.0 spec,"
                    f" section 8.4.1). Keeping the last one.",
                    XISFWarning,
                )
            properties[prop_id] = prop
        return properties

    def get_images_metadata(self):
        """Provides the metadata of all image blocks contained in the XISF File, extracted from
        the header (<Image> core elements). To get the actual image data, see read_image().

        It outputs a dictionary m_i for each image, with the following structure:
        ```
        m_i = {
            'geometry': (dim1, ..., dimN, channels), # N >= 1; the trailing item is always the channel count
            'location': (pos, size), # used internally in read_image()
            'dtype': np.dtype('...'), # derived from sampleFormat argument
            'compression': (codec, uncompressed_size, item_size), # optional
            'key': 'value', # other <Image> attributes are simply copied
            ...,
            'FITSKeywords': { <fits_keyword>: fits_keyword_values_list, ... },
            'XISFProperties': { <xisf_property_name>: property_dict, ... }
        }

        where:

        fits_keyword_values_list = [ {'value': <value>, 'comment': <comment> }, ...]
        property_dict = {'id': <xisf_property_name>, 'type': <xisf_type>, 'value': property_value, ...}
        ```

        A decoder shall treat an object it does not support as unavailable, report
        the situation, and keep the rest of the XISF unit accessible (spec 7). An
        image this package cannot read therefore keeps its entry in this list, so
        that the indices of the images after it do not shift, and carries an
        'unavailable' key with the reason instead of the metadata above. Reading it
        with read_image() raises XISFError.

        Returns:
            list [ m_0, m_1, ..., m_{n-1} ] where m_i is a dict as described above.

        """
        return self._images_meta

    def get_file_metadata(self):
        """Provides the metadata from the header of the XISF File (<Metadata> core elements).

        Returns:
            dictionary with one entry per property: { <xisf_property_name>: property_dict, ... }
            where:
            ```
            property_dict = {'id': <xisf_property_name>, 'type': <xisf_type>, 'value': property_value, ...}
            ```

        """
        return self._file_meta

    def get_metadata_xml(self):
        """Returns the complete XML header as a xml.etree.ElementTree.Element object.

        Returns:
            xml.etree.ElementTree.Element: complete XML XISF header
        """
        return self._xisf_header_xml

    def _read_data_block(self, elem, xml_elem):
        # xml_elem is the XML element that serialized the data block; it is needed
        # by the 'inline' and 'embedded' locations, whose contents are stored in the
        # XML serialization and not in the parsed metadata dict (elem).
        method = elem["location"][0]
        if method == "inline":
            return self._read_inline_data_block(elem, xml_elem)
        elif method == "embedded":
            return self._read_embedded_data_block(elem, xml_elem)
        elif method == "attachment":
            return self._read_attached_data_block(elem)
        else:
            raise NotImplementedError(f"Data block location type '{method}' not implemented: {elem}")

    def _verify_data_block_checksum(self, data, elem, owner):
        """Verify the checksum attribute of a data block, if it declares one.

        A decoder shall verify the checksum when the attribute is present
        (spec 10.5), and the verification takes place before the block is made
        available to the caller. This is called on the serialized block, before
        decompression, so that altered compressed data is never decompressed
        (spec 10.6.1).

        A block that fails verification is normally returned anyway when the
        object was opened with verify_checksums=False, since an uncompressed
        block is inert and the user has asked to see the data regardless. That
        is not possible for a compressed block: a failed digest means the bytes
        are altered, and decompressing altered data is how a decoder ends up
        returning silently wrong pixels. lz4 and zstd in particular decompress
        a corrupt block without raising, and zlib raises an error that says
        nothing about checksums. A mismatch on a compressed block is therefore
        always an error, whatever verify_checksums is set to, and the flag only
        governs whether the failure of an uncompressed block is fatal.
        """
        if "checksum" not in elem:
            return
        algorithm, expected = self._parse_checksum(elem["checksum"], owner)
        computed = self._compute_checksum(algorithm, data)
        if computed == expected:
            return
        message = (
            f"{owner} fails checksum verification: it declares"
            f" {algorithm}:{expected} but its data block digests to"
            f" {algorithm}:{computed}. The data has been altered or corrupted"
            f" (XISF 1.0 spec, section 10.5)"
        )
        if not self._verify_checksums:
            if "compression" in elem:
                raise XISFError(
                    f"{message}. Its data block is compressed, and decompressing"
                    f" data that is known to be altered would return wrong pixels"
                    f" without reporting an error, so this is not returned"
                    f" despite verify_checksums=False"
                )
            warnings.warn(
                f"{message}. Returning the data anyway, since this XISF object"
                f" was opened with verify_checksums=False",
                XISFWarning,
            )
            return
        raise XISFError(message)

    def _block_owner(self, elem):
        """A human-readable name for the element that serialized a data block."""
        kind = elem.get("type") and "Property" or "Image"
        return f"{kind} {elem.get('id', '<unknown>')}"

    def _read_inline_data_block(self, elem, xml_elem):
        method, encoding = elem["location"]
        assert method == "inline"
        # An inline data block is serialized in the character contents of the element
        return self._decode_inline_or_embedded_data(encoding, xml_elem.text, elem)

    def _read_embedded_data_block(self, elem, xml_elem):
        assert elem["location"][0] == "embedded"
        # An embedded data block is serialized in the character contents of a child
        # Data element, which also carries the encoding and compression attributes
        data_elem = xml_elem.find("xisf:Data", XISF._xml_ns)
        if data_elem is None:
            raise ValueError(f"Embedded data block with no child Data element: {elem}")
        data_dict = dict(elem)
        if "compression" in data_elem.attrib:
            data_dict["compression"] = XISF._parse_compression(
                data_elem.attrib["compression"]
            )
            # The subblocks attribute belongs to the same element as the
            # compression attribute it describes (spec 10.6)
            data_dict.pop("subblocks", None)
            if "subblocks" in data_elem.attrib:
                data_dict["subblocks"] = XISF._parse_subblocks(
                    data_elem.attrib["subblocks"]
                )
        # The checksum attribute belongs to the element that serializes the block,
        # not to the child Data element (spec 10.5), so it is taken from elem
        return self._decode_inline_or_embedded_data(
            data_elem.attrib["encoding"], data_elem.text, data_dict
        )

    def _decode_inline_or_embedded_data(self, encoding, data, elem):
        # Base16 data is serialized in lowercase (see the XISF 1.0 spec), so
        # casefold=True is required to accept it
        encodings = {
            "base64": base64.b64decode,
            "hex": lambda d: base64.b16decode(d, casefold=True),
        }
        if encoding not in encodings:
            # Reported against the object that owns the block, so that the user can
            # tell which one is unavailable while the rest of the XISF unit stays
            # accessible (spec 7)
            raise NotImplementedError(
                f"{self._block_owner(elem)} is not supported: data block encoding"
                f" type '{encoding}' not implemented"
            )

        data = encodings[encoding](data)
        # The digest is taken over the decoded binary data, not over its Base64 or
        # Base16 text (spec 10.5), and before decompression, since a compressed
        # block is verified as the compressed data (spec 10.6.1)
        self._verify_data_block_checksum(data, elem, self._block_owner(elem))
        if "compression" in elem:
            data = XISF._decompress(data, elem, self._threads)

        return data

    def _read_attached_data_block(self, elem):
        # Position and size of the Data Block containing the image data
        method, pos, size = elem["location"]

        assert method == "attachment"

        with open(self._fname, "rb") as f:
            f.seek(pos)
            data = f.read(size)

        # Verified as the serialized block, before decompression (spec 10.6.1)
        self._verify_data_block_checksum(data, elem, self._block_owner(elem))
        if "compression" in elem:
            data = XISF._decompress(data, elem, self._threads)

        return data

    def read_image(self, n=0, data_format="channels_last"):
        """Extracts an image from a XISF object.

        Images of any dimensionality N >= 1 are supported. The geometry attribute
        is dim1:...:dimN:channel-count, so the trailing item is always the channel
        count and never a spatial dimension (spec 11.5.1).

        The returned array is a read-only view on the decoded data, not a copy:
        it does not own its memory and cannot be modified in place. This is
        deliberate, since copying the array costs more than reading it (a
        256 MB image measures 125 ms to read against 154 ms extra to copy). To
        obtain a writable array, copy it, either with ndarray.copy() or with
        np.array(result).

        The data block byte order is honored (spec 10.4), so blocks in either
        byte order are decoded, and the returned array is always in the machine's
        byte order. A block needing a byte swap is a copy rather than a view, and
        is therefore writable.

        Note that the two data_format values do not have the same memory
        layout. Planar pixel storage decodes to (channels, *dims) in memory, so
        'channels_first' returns a C-contiguous array while 'channels_last' is a
        transposed view and is not C-contiguous. If you need the writable copy
        to be C-contiguous as well, use .copy() or np.array(result, order='C'),
        since np.array() alone defaults to order='K' and preserves the
        transposed layout.

        Args:
            n: index of the image to extract in the list returned by get_images_metadata()
            data_format: channels axis can be 'channels_first' or 'channels_last' (as used in
            keras/tensorflow, pyplot's imshow, etc.), 0 by default.

        Returns:
            Read-only Numpy ndarray with the image data, in the requested format
            (channels_first or channels_last). The shape is (dim1, ..., dimN,
            channels) for channels_last and (channels, dim1, ..., dimN) for
            channels_first. The array does not own its memory; see the note above
            if you need a writable one.

        """
        try:
            meta = self._images_meta[n]
        except IndexError as e:
            if self._xisf_header is None:
                raise RuntimeError("No file loaded") from e
            elif not self._images_meta:
                raise ValueError("File does not contain image data") from e
            else:
                raise ValueError(
                    f"Requested image #{n}, valid range is [0..{len(self._images_meta) - 1}]"
                ) from e

        # geometry is dim1:...:dimN:channel-count, so the channel count is the
        # trailing item and the spatial dimensions precede it (spec 11.5.1). dim1
        # is the X-axis, which is the last numpy axis, so the spatial dimensions
        # are reversed back into numpy array order.
        geometry = meta["geometry"]
        channels = geometry[-1]
        dims = geometry[:-1][::-1]

        if "unavailable" in meta:
            # The image could not be parsed at open time; see _analyze_header
            raise XISFError(
                f"Image #{n} is unavailable: {meta['unavailable']}"
            )

        data = self._read_data_block(meta, self._images_xml[n])
        dtype = self._dtype_for_byte_order(meta["dtype"], meta["byteOrder"])
        im_data = np.frombuffer(data, dtype=dtype)
        # Decode according to the pixel storage model: planar stores each channel
        # as a contiguous run of samples, while normal stores the samples of each
        # pixel together (spec 8.5.3). The default is the planar model
        # (spec 11.5.2). Both are read as (channels, *dims) here, since that is
        # the memory order the two models have in common.
        if meta.get("pixelStorage", "Planar") == "Planar":
            im_data = im_data.reshape((channels, *dims))
        else:
            im_data = np.moveaxis(im_data.reshape((*dims, channels)), -1, 0)
        if data_format == "channels_last":
            im_data = np.moveaxis(im_data, 0, -1)
        # The block was decoded with the dtype that interprets the serialized
        # bytes, which for a non-native byteOrder is not the native dtype.
        # Convert it, so the caller always receives an array in the machine's
        # byte order. This allocates a new array, which is unavoidable since the
        # block is a read-only view, and it also makes the result writable.
        if dtype != meta["dtype"]:
            im_data = im_data.astype(meta["dtype"])
        return im_data

    @staticmethod
    def read(fname, n=0, image_metadata=None, xisf_metadata=None):
        """Convenience method for reading a file containing a single image.

        Args:
            fname (string): filename
            n (int, optional): index of the image to extract (in the list returned by get_images_metadata()). Defaults to 0.
            image_metadata (dict, optional): dictionary that will be updated with the metadata of the image.
              If None, the image metadata is not collected, since the caller has
              nowhere to receive it. Defaults to None.
            xisf_metadata (dict, optional): dictionary that will be updated with the metadata of the file.
              If None, the file metadata is not collected, since the caller has
              nowhere to receive it. Defaults to None.

        Returns:
            [np.ndarray]: Numpy ndarray with the image data, in the requested format (channels_first or channels_last).
            The array is a read-only view on the decoded data and cannot be modified in place;
              pass it to np.array() or call .copy() if you need a writable array, as read_image() does.
        """
        xisf = XISF(fname)
        # These are only output parameters, so there is nothing to collect into
        # when the caller has not provided a dictionary. Their previous default
        # was a shared mutable dict, which accumulated the metadata of every
        # file read without ever being visible to the caller.
        if xisf_metadata is not None:
            xisf_metadata.update(xisf.get_file_metadata())
        if image_metadata is not None:
            image_metadata.update(xisf.get_images_metadata()[n])
        return xisf.read_image(n)

    # if 'colorSpace' is not specified, im_data.shape[2] dictates if colorSpace is 'Gray' or 'RGB'
    @staticmethod
    def _resolve_image_data(im_data, pixel_storage=None):
        """Split an image array into its spatial dimensions and channel count.

        The XISF geometry attribute is dim1:...:dimN:channel-count, where N >= 1
        is the dimensionality of the image and the channel count is always a
        separate trailing item, never one of the dimensions (spec 11.5.1). A
        numpy array carries no such distinction, so the channel axis is inferred:

        Args:
            im_data: an array of at least one dimension. A 1-D or 2-D array is
                always single-channel. A 3-D array is taken as
                (dim1, dim2, channels) for the normal model when the trailing
                axis is 1 or 3, otherwise as (channels, dim1, dim2) for the
                planar model when the leading axis is 1 or 3, and otherwise as
                three single-channel dimensions. An array of four or more axes
                is always taken as purely spatial.
            pixel_storage: 'normal', 'planar', or None to infer the layout from
                the shape. When given explicitly, the array must be at least
                2-D, and its channel axis is the trailing axis for 'normal' or
                the leading axis for 'planar'.

        Returns:
            The spatial dimension lengths, the channel count, and the storage
            model assumed for the input. The array is not transposed here; the
            caller reorders it with _reorder_to_dims.
        """
        if not isinstance(im_data, np.ndarray):
            raise XISFError(
                f"im_data must be a numpy ndarray, got {type(im_data).__name__}"
            )
        if im_data.ndim < 1:
            # geometry is dim1:...:dimN:channel-count with N >= 1, so an image
            # must have at least one dimension besides its channel count
            raise XISFError(
                f"im_data must have at least one dimension, got a 0-D array"
            )
        if 0 in im_data.shape:
            # every dimi item shall be greater than zero (spec 11.5.1)
            raise XISFError(
                f"Every geometry dimension shall be greater than zero (spec"
                f" 11.5.1), got an array of shape {im_data.shape}"
            )

        if pixel_storage is None:
            if im_data.ndim == 3:
                if im_data.shape[2] in (1, 3):
                    # Retain the historical inference so existing callers are
                    # unaffected: a trailing 1 or 3 is the channel count.
                    return im_data.shape[:2], im_data.shape[2], "normal"
                if im_data.shape[0] in (1, 3):
                    return im_data.shape[1:], im_data.shape[0], "planar"
            # One or two axes, or an array with no axis that could plausibly be
            # a channel count, is a single-channel image of that dimensionality.
            return im_data.shape, 1, "planar"

        if not isinstance(pixel_storage, str):
            raise XISFError(
                f"pixel_storage must be 'planar' or 'normal', got"
                f" {pixel_storage!r}"
            )
        pixel_storage = pixel_storage.lower()

        if pixel_storage == "normal":
            if im_data.ndim < 2:
                raise XISFError(
                    f"pixel_storage='normal' expects a trailing channel axis, so"
                    f" im_data must have at least two dimensions, got shape"
                    f" {im_data.shape}"
                )
            return im_data.shape[:-1], im_data.shape[-1], "normal"
        if pixel_storage == "planar":
            if im_data.ndim < 2:
                raise XISFError(
                    f"pixel_storage='planar' expects a leading channel axis, so"
                    f" im_data must have at least two dimensions, got shape"
                    f" {im_data.shape}"
                )
            return im_data.shape[1:], im_data.shape[0], "planar"
        raise XISFError(
            f"pixel_storage must be 'planar' or 'normal', got {pixel_storage!r}"
        )

    @staticmethod
    def _reorder_to_dims(im_data, dims, channels, storage):
        """Reorder an image array to (channels, *dims) as the planar model stores it.

        In the planar model each channel is stored as a contiguous sequence of
        pixel samples, and channels are stored consecutively in increasing order
        of channel index (spec 8.5.3.1). The samples of a channel are stored in
        pixel coordinate order with the first coordinate varying fastest, which
        is exactly the memory order of a C-contiguous (channels, *dims) array.

        Args:
            im_data: the input array.
            dims: spatial dimension lengths, in axis order.
            channels: the channel count.
            storage: 'normal' for a trailing channel axis, 'planar' for a leading one.
        """
        if storage == "normal":
            # move the trailing channel axis to the front
            im_data = np.moveaxis(im_data, -1, 0)
        return np.ascontiguousarray(im_data).reshape((channels, *dims))

    @staticmethod
    def _color_space_for_channels(channels):
        """Return the XISF colorSpace literal for a channel count.

        Table 14 in spec 11.5.2 permits exactly three literals, Gray, RGB and
        CIELab, and RGB and CIELab are each defined over three nominal channels.
        That does not constrain the total channel count: spec 8.5.1 calls the
        first channels strictly required to define the color model the nominal
        channels and everything beyond them alpha channels, and 11.5.1 requires
        only that the channel count be greater than zero. So any other count is
        valid, and the nominal channels are grayscale with the remainder as
        alpha channels. Gray is the default assumed for an image without a
        colorSpace attribute (11.5.2), so it is also the right literal here.
        """
        if channels == 3:
            return "RGB"
        return "Gray"

    @staticmethod
    def _serialize_header(xisf_header_xml):
        """Serialize an XISF header, including its XML declaration.

        The XISF 1.0 specification, section 9.5, requires a valid XISF header
        to begin with the following XML declaration::

            <?xml version="1.0" encoding="UTF-8"?>

        ET.tostring() writes its own declaration using single quotes and the
        non-IANA encoding name 'utf8', so the required declaration is written
        here and ET.tostring() is asked only for the document element.
        """
        declaration = b'<?xml version="1.0" encoding="UTF-8"?>\n'
        body = ET.tostring(xisf_header_xml, encoding="UTF-8")
        return declaration + body

    # For float sample formats, bounds="0:1" is assumed
    @staticmethod
    def write(
        fname,
        im_data,
        creator_app=None,
        image_metadata=None,
        xisf_metadata=None,
        codec=None,
        shuffle=False,
        level=None,
        pixel_storage=None,
        checksum="sha-1",
        subblock_size=4 * 1024 * 1024,
        threads=None,
    ):
        """Writes an image (numpy array) to a XISF file. Compression may be requested but it only
        will be used if it actually reduces the data size.

        Args:
            fname: filename (will overwrite if existing)
            im_data: numpy ndarray with the image data. Arrays of any dimensionality
              N >= 1 are written, with the geometry written as
              dim1:...:dimN:channel-count (spec 11.5.1). A 1-D or 2-D array is
              single-channel. A 3-D array is interpreted according to pixel_storage, so
              pass it explicitly if the shape is ambiguous. An array of four or more axes
              is written as purely spatial dimensions. The array shall be in the
              machine's byte order, which is the byte order written to the file
              (spec 10.4); an array with an explicit foreign byte order raises
              XISFError rather than being written with a byteOrder attribute that
              misdescribes it. Convert it with, for example,
              im_data.astype(im_data.dtype.newbyteorder("=")).
            creator_app: string for XISF:CreatorApplication file property (defaults to python version in None provided)
            image_metadata: dict with the same structure described for m_i in get_images_metadata().
              Only 'id', 'offset', 'imageType', 'bounds', 'colorSpace', 'orientation', 'uuid',
              'FITSKeywords' and 'XISFProperties' keys are actually written.
              The 'id' defaults to 'image' and shall match [_a-zA-Z][_a-zA-Z0-9]* (spec 11.5.2), an
              invalid one raises XISFError. The 'offset' key is the optional Image offset
              attribute (a non-negative floating point pedestal, spec 11.5.2); it is omitted
              when zero or absent. The 'imageType' key is the Image imageType attribute
              (spec 11.5.1), one of 'Bias', 'Dark', 'Flat', 'Light', 'MasterBias',
              'MasterDark', 'MasterFlat', 'MasterLight', 'DefectMap', 'RejectionMapHigh',
              'RejectionMapLow', 'BinaryRejectionMapHigh', 'BinaryRejectionMapLow',
              'SlopeMap' or 'WeightMap'; any other value raises XISFError. The spec makes
              it mandatory for raw bias, dark, flat and light frames, and strongly
              recommends it for every other type, so pass it whenever the type is
              known; it is omitted when absent. A binary rejection map should be a
              uint8 image, and any other dtype is written with an XISFWarning.
              'bounds' is the representable range (spec 11.5.1), as 'lower:upper' text or a
              (lower, upper) pair of finite numbers with lower < upper. It is required for
              float images, for which '0:1' is written when it is absent; for an integer
              image it is written only when it differs from the default [0, 2^k - 1].
              'colorSpace' is 'Gray', 'RGB' or 'CIELab' (spec 11.5.2), and defaults to RGB
              for exactly 3 channels and Gray otherwise. RGB and CIELab need at least 3
              channels, and channels beyond the nominal ones are alpha channels (spec
              8.5.1), so 4 channels with 'RGB' are RGB plus alpha; 'Gray' with exactly 3
              channels is written with an XISFWarning, since it makes two of them alpha.
              'orientation' is one of '0', 'flip', '90', '90;flip', '-90', '-90;flip',
              '180' or '180;flip' (spec 11.5.2); it describes im_data as given, so drop it
              if the data were reoriented. 'uuid' is a version 4 UUID in canonical form,
              as text or a uuid.UUID, or True to generate a new one (spec 11.5.2); a
              uuid read from another file identifies that image, so pass True instead
              when writing a different image. Invalid values of any of these keys raise
              XISFError.
              The rest of the keys, such as 'geometry', 'sampleFormat'
              and 'pixelStorage', are derived from im_data and ignored.
            xisf_metadata: file metadata, dict with the same structure returned by get_file_metadata()
            codec: compression codec ('zlib', 'lz4', 'lz4hc' or 'zstd'), or None to disable compression
            shuffle: whether to apply byte-shuffling before compression (ignored if codec is None). Recommended
              for 'lz4' ,'lz4hc' and 'zstd' compression algorithms.
            level: codec-native compression level, or None for the codec default.
              For zlib, 0..9 (default: 6), where 0 requests no compression; for lz4hc,
              1..12 (default: 9); for zstd, 1..22 (default: 3). Higher means more
              compression. Ignored for lz4, which has no compression level. The
              level is reported in the codec-independent XISF:CompressionLevel file
              property on the spec's 1..100 scale (spec 11.4.1).
            pixel_storage: pixel storage model of im_data, using the spec naming
              (spec 8.5.3). 'planar' (channels first) means a (channels, *dims) array,
              which is the 'channels_first' layout used by keras and TensorFlow;
              'normal' (channels last) means a (*dims, channels) array, which is the
              'channels_last' layout used by numpy, matplotlib and most image tooling.
              When given, im_data must have at least two dimensions and the channel
              count is the leading axis for 'planar' or the trailing axis for 'normal'.
              Defaults to None, which infers the layout from the shape: a 3-D array
              with a trailing dimension of 1 or 3 is read as (dim1, dim2, channels),
              one with a leading dimension of 1 or 3 as (channels, dim1, dim2), and
              anything else is treated as single-channel spatial dimensions.
            checksum: the cryptographic hashing algorithm used for the checksum
              attribute of every data block written, one of 'sha-1' (the default,
              and the algorithm recommended by the spec), 'sha-256', 'sha-512',
              'sha3-256' or 'sha3-512'. The alternate spellings without the
              hyphen are accepted too. True is the same as 'sha-1', and False or
              None writes no checksums. The digest is computed for the serialized
              block, so for a compressed block it is the digest of the compressed
              data (spec 10.6.1), and the algorithms applied are listed in the
              XISF:ChecksumAlgorithms file property.
            subblock_size: uncompressed length in bytes of the compression
              subblocks the image data block is divided into (spec 10.6), 4 MiB
              by default. Ignored if codec is None. Byte shuffling, if requested,
              is applied to the whole block before its division into subblocks.
              Each subblock is compressed independently, so they can be
              compressed in parallel, and a subblock that compression does not
              shorten is stored uncompressed (spec 10.6.1). A block no longer
              than subblock_size is written as a single block, without a
              subblocks attribute. None disables subblocks: the whole block is
              compressed at once and threads is ignored.
              Compatibility: the uncompressed subblocks written here are defined
              by Revision 2 of the XISF 1.0 spec (10.6.1), and decoders that do
              not implement Revision 2 or newer may fail to read them. Pass
              subblock_size=None to write files for such decoders.
            threads: number of threads compressing subblocks concurrently, or
              None (the default) for os.cpu_count(). Ignored if codec or
              subblock_size is None. The output does not depend on it.
        Returns:
            bytes_written: the total number of bytes written into the output file.
            codec: The codec actually used, i.e., None if compression did not reduce the data block size so
              compression was not finally used.

        """
        checksum_algorithm = XISF._validate_checksum_algorithm(checksum)
        if codec is not None:
            XISF._validate_subblock_args(codec, subblock_size, threads)

        if image_metadata is None:
            image_metadata = {}

        if xisf_metadata is None:
            xisf_metadata = {}

        # Data block alignment
        blk_sz = xisf_metadata.get("XISF:BlockAlignmentSize", {"value": XISF._block_alignment_size})[
            "value"
        ]
        # Maximum inline block size (larger will be attached instead)
        max_inline_blk_sz = xisf_metadata.get(
            "XISF:MaxInlineBlockSize", {"value": XISF._max_inline_block_size}
        )["value"]

        # Split the array into spatial dimensions and a channel count before any
        # metadata is derived from it, so that geometry and the data block always
        # agree (spec 11.5.1: geometry is dim1:...:dimN:channel-count, N >= 1)
        dims, channels, input_storage = XISF._resolve_image_data(im_data, pixel_storage)

        # The data block is serialized as-is with tobytes(), so its byte order is
        # the byte order of im_data, and the byteOrder attribute declared for it is
        # derived from the machine. An array that is not already in the machine's
        # byte order would therefore be written with a byteOrder attribute that
        # misdescribes it, so it is rejected instead of silently corrupting the
        # file. Endianness is immaterial for single-byte sample formats.
        if im_data.dtype.itemsize > 1 and im_data.dtype.byteorder not in (
            "=",
            "|",
            sys.byteorder,
        ):
            raise XISFError(
                f"im_data has byte order '{im_data.dtype.str}', but the machine is"
                f" {sys.byteorder}-endian and the data block is written as-is."
                f" Convert it first, for example with"
                f" im_data.astype(im_data.dtype.newbyteorder('='))"
            )
        im_data = XISF._reorder_to_dims(im_data, dims, channels, input_storage)
        # geometry is dim1:...:dimN:channel-count (spec 11.5.1), where dim1 is the
        # X-axis and dimN the Y-axis for a 2-D image. A numpy array is indexed
        # rows-first, so dim1 is the *last* array axis. The spatial dimensions are
        # therefore emitted in reverse array order, and the data block keeps the
        # array order, in which the first array axis varies fastest.
        geometry = ":".join(str(dim) for dim in (*reversed(dims), channels))

        # Prepare basic image metadata
        def _create_image_metadata(id):
            image_attrs = {"id": id}
            image_attrs["geometry"] = geometry
            image_attrs["colorSpace"] = XISF._color_space_for_channels(channels)
            # A baseline encoder shall write pixel data in the planar storage
            # model (spec 7.1). It is also the default a decoder assumes when the
            # attribute is absent (spec 11.5.2), but it is written explicitly so
            # that the model is never ambiguous.
            image_attrs["pixelStorage"] = "Planar"
            image_attrs["sampleFormat"] = XISF._get_sampleFormat(im_data.dtype)
            if image_attrs["sampleFormat"].startswith("Float"):
                image_attrs["bounds"] = "0:1"  # Assumed
            # The data block is serialized as im_data.tobytes(), so it carries
            # whatever byte order im_data has, and the byteOrder attribute
            # declares that (spec 10.4). It is derived from the machine, since
            # _check_native_byte_order has already rejected any array that does
            # not already be in the machine's byte order, so the attribute is
            # only ever needed to spell out the little-endian default. It is
            # meaningless for single-byte sample formats, which have no byte
            # order to declare.
            if sys.byteorder == "big" and im_data.dtype.itemsize > 1:
                image_attrs["byteOrder"] = "big"
            return image_attrs

        # Serialize a data block, with optional compression (i.e., when codec is not None)
        # Compression will be only applied if effectively reduces size
        def _serialize_data_block(data, attr_dict, codec, level, shuffle):
            data_block = data.tobytes()
            uncompressed_size = data.nbytes

            if codec is None:
                return data_block, uncompressed_size, None

            # Byte shuffling applies to the entire data block, before its
            # division into subblocks (spec 10.6)
            shuffled = XISF._shuffle(data_block, data.itemsize) if shuffle else data_block
            if subblock_size is not None and uncompressed_size > subblock_size:
                stored, lengths = XISF._compress_subblocks(
                    shuffled, codec, level, subblock_size, threads
                )
            else:
                if codec in ("lz4", "lz4hc") and uncompressed_size > XISF._lz4_max_input_size:
                    raise XISFError(
                        f"The image data block has {uncompressed_size} bytes, more than"
                        f" the {codec} codec can compress at once"
                        f" ({XISF._lz4_max_input_size} bytes): pass a subblock_size to"
                        f" divide it into compression subblocks (spec 10.6)"
                    )
                compressed = XISF._compress_subblock(shuffled, codec, level)
                stored, lengths = [compressed], None
            compressed_size = sum(len(b) for b in stored)

            if compressed_size >= uncompressed_size:
                # If there's no gain in compressing, just discard the compressed block,
                # and write it without a compression attribute (spec 10.6.1).
                # See https://pixinsight.com/forum.old/index.php?topic=10942.msg68043#msg68043
                # (In fact, PixInsight will show garbage image data if the data block is
                # compressed but the uncompressed size is smaller)
                return data_block, uncompressed_size, None

            # Add 'compression' image attribute: (codec:uncompressed-size[:item-size])
            if shuffle:
                codec_str = codec + "+sh"
                attr_dict["compression"] = f"{codec_str}:{uncompressed_size}:{data.itemsize}"
            else:
                codec_str = codec
                attr_dict["compression"] = f"{codec}:{uncompressed_size}"
            # Subblocks are stored contiguously, in the order the subblocks
            # attribute describes them (spec 10.6)
            if lengths is not None:
                attr_dict["subblocks"] = ":".join(f"{c},{u}" for c, u in lengths)
            return b"".join(stored), compressed_size, codec_str

        # Overwrites/creates XISF metadata
        def _update_xisf_metadata(creator_app, blk_sz, max_inline_blk_sz, codec_str, level):
            # Create file metadata
            xisf_metadata["XISF:CreationTime"] = {
                "id": "XISF:CreationTime",
                # spec 11.4.1 declares XISF:CreationTime of type TimePoint
                "type": "TimePoint",
                # A time point should always specify a time zone; UTC as "Z"
                "value": datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
            }
            xisf_metadata["XISF:CreatorApplication"] = {
                "id": "XISF:CreatorApplication",
                "type": "String",
                "value": creator_app if creator_app else XISF._creator_app,
            }
            xisf_metadata["XISF:CreatorModule"] = {
                "id": "XISF:CreatorModule",
                "type": "String",
                "value": XISF._creator_module,
            }
            _OSes = {
                "linux": "Linux",
                "win32": "Windows",
                "cygwin": "Windows",
                "darwin": "macOS",
            }
            xisf_metadata["XISF:CreatorOS"] = {
                "id": "XISF:CreatorOS",
                "type": "String",
                "value": _OSes[sys.platform],
            }
            xisf_metadata["XISF:BlockAlignmentSize"] = {
                "id": "XISF:BlockAlignmentSize",
                "type": "UInt16",
                "value": blk_sz,
            }
            xisf_metadata["XISF:MaxInlineBlockSize"] = {
                "id": "XISF:MaxInlineBlockSize",
                "type": "UInt16",
                "value": max_inline_blk_sz,
            }
            if codec_str is not None:
                # Add XISF:CompressionCodecs and XISF:CompressionLevel to file metadata
                xisf_metadata["XISF:CompressionCodecs"] = {
                    "id": "XISF:CompressionCodecs",
                    "type": "String",
                    "value": codec_str,
                }
                # XISF:CompressionLevel is optional: codecs without a level
                # (lz4) report none, so any stale value is dropped.
                abstract_level = XISF._compression_level_property(codec_str, level)
                if abstract_level is None:
                    xisf_metadata.pop("XISF:CompressionLevel", None)
                else:
                    xisf_metadata["XISF:CompressionLevel"] = {
                        "id": "XISF:CompressionLevel",
                        "type": "Int",
                        "value": abstract_level,
                    }
            else:
                # Remove compression metadata if there is no compressed block
                xisf_metadata.pop("XISF:CompressionCodecs", None)
                xisf_metadata.pop("XISF:CompressionLevel", None)

        def _compute_attached_positions(hdr_prov_sz, attached_blocks_locations):
            # Computes aligned position nearest to the given one
            _aligned_position = lambda pos: ((pos + blk_sz - 1) // blk_sz) * blk_sz

            # Iterates data block positions until header size stabilizes
            # (positions are represented as strings in the header so their
            # values may impact header size, therefore changing data block
            # positions in the file)
            hdr_sz = hdr_prov_sz
            prev_sum_len_positions = 0
            while True:
                # account for the size of the (provisional) header
                pos = _aligned_position(hdr_sz)

                # positions for data blocks of properties with attachment location
                sum_len_positions = 0
                for loc in attached_blocks_locations:
                    # Save the (possibly provisional) position
                    loc['position'] = pos
                    # Accumulate the size of the position string
                    sum_len_positions += len(str(pos))
                    # Fast forward position adding the size, honoring alignment
                    pos = _aligned_position(pos + loc['size'])

                if sum_len_positions == prev_sum_len_positions:
                    break

                prev_sum_len_positions = sum_len_positions
                hdr_sz = hdr_prov_sz + sum_len_positions

            # Update data blocks positions in XML Header
            for b in attached_blocks_locations:
                xml_elem, pos, sz = b["xml"], b["position"], b["size"]
                xml_elem.attrib["location"] = XISF._to_location(("attachment", pos, sz))

        # Zero padding (used for reserved fields and data block alignment)
        def _zero_pad(length):
            assert length >= 0
            return (0).to_bytes(length, byteorder="little")

        # Add the checksum attribute to every element that serializes a data
        # block. It is done in one pass over the assembled header rather than in
        # each of the branches that build a data block, so that image and
        # property blocks are all covered, and only for elements that actually
        # have one. The digest is taken over the serialized block: the decoded
        # binary data rather than its Base64 or Base16 text for an inline or
        # embedded block (spec 10.5), and the compressed data for a compressed
        # block (spec 10.6.1).
        def _add_checksums(header_xml, attached_blocks_locations, algorithm):
            if algorithm is None:
                return set()
            algorithms = set()

            def _digest_of(data):
                algorithms.add(algorithm)
                return f"{algorithm}:{XISF._compute_checksum(algorithm, data)}"

            # Attached blocks: their serialized bytes are the bytes to be written.
            # A Vector or Matrix property block is held as an ndarray and written
            # as its buffer, so it is converted the same way before hashing.
            for block in attached_blocks_locations:
                data = block["data"]
                if isinstance(data, np.ndarray):
                    data = data.tobytes()
                block["xml"].attrib["checksum"] = _digest_of(data)

            # Inline and embedded blocks: the serialized bytes are the element text
            # encoded, so they are recovered from it
            for elem in header_xml.iter():
                location = elem.attrib.get("location")
                if not location or not location.startswith("inline:"):
                    continue
                encoding = location.partition(":")[2]
                encodings = {
                    "base64": lambda t: base64.b64decode(t),
                    "hex": lambda t: base64.b16decode(t, casefold=True),
                }
                data = encodings[encoding](elem.text or "")
                elem.attrib["checksum"] = _digest_of(data)

            return algorithms

        # __/ Prepare image and its metadata \__________
        im_id = image_metadata.get("id", "image")
        XISF._validate_image_id(im_id)
        im_attrs = _create_image_metadata(im_id)

        # Optional Image offset attribute: a non-negative floating point pedestal
        # added to every pixel sample (spec 11.5.2). Its default is zero, so a
        # zero offset is omitted rather than serialized.
        offset = image_metadata.get("offset")
        if offset is not None:
            try:
                offset_value = float(offset)
            except (TypeError, ValueError):
                raise XISFError(
                    f"Image offset {offset!r} is not a floating point number"
                ) from None
            if not (0.0 <= offset_value < float("inf")):
                raise XISFError(
                    "Image offset must be a finite, non-negative number,"
                    f" got {offset!r}"
                )
            if offset_value:
                im_attrs["offset"] = str(offset_value)

        # Image type (spec 11.5.1): mandatory for raw bias, dark, flat and light
        # frames, and strongly recommended for every other type. Only the caller
        # knows what the image is, so it is written when given and omitted
        # otherwise.
        image_type = image_metadata.get("imageType")
        if image_type is not None:
            XISF._validate_image_type(image_type, im_data.dtype)
            im_attrs["imageType"] = image_type

        # Representable range (spec 11.5.1): required for floating point
        # images, for which [0, 1] is assumed unless given, and written for an
        # integer image only when it differs from the default [0, 2^k - 1]
        bounds = XISF._image_bounds(image_metadata.get("bounds"), im_data.dtype)
        if bounds is None:
            im_attrs.pop("bounds", None)
        else:
            im_attrs["bounds"] = bounds

        # Color space (spec 11.5.2), derived from the channel count unless given
        color_space = image_metadata.get("colorSpace")
        if color_space is not None:
            XISF._validate_color_space(color_space, channels)
            im_attrs["colorSpace"] = color_space

        # Orientation (spec 11.5.2): how the image should be rotated and/or
        # flipped to be represented visually. It describes the data as given,
        # which write() never reorients.
        orientation = image_metadata.get("orientation")
        if orientation is not None:
            XISF._validate_orientation(orientation)
            im_attrs["orientation"] = orientation

        # UUID (spec 11.5.2): a version 4 UUID, in canonical form. True
        # generates a new one.
        image_uuid = image_metadata.get("uuid")
        if image_uuid is not None and image_uuid is not False:
            im_attrs["uuid"] = XISF._image_uuid(image_uuid)

        im_data_block, data_size, codec_str = _serialize_data_block(
            im_data, im_attrs, codec, level, shuffle
        )

        # Assemble location attribute, *provisional* until we can compute the data block position
        im_attrs["location"] = XISF._to_location(("attachment", "", data_size))

        # __/ Build (provisional) XML Header \__________
        # (for attached data blocks, the location is provisional)
        #   Convert metadata (dict) to XML Header
        xisf_header_xml = ET.Element("xisf", XISF._xisf_attrs)

        #   Image
        image_xml = ET.SubElement(xisf_header_xml, "Image", im_attrs)

        #     Image FITSKeywords
        for kw_name, kw_values in image_metadata.get("FITSKeywords", {}).items():
            XISF._insert_fitskeyword(image_xml, kw_name, kw_values)

        # attached_blocks_locations will reference every element whose data block is to be attached
        #   = [{"xml": ElementTree, "position": int, "size": int, "data": ndarray or str}]
        #   (position key is actually a placeholder, it will be overwritten by
        #   _compute_attached_positions)
        # The first element is the image (*provisional* location):
        attached_blocks_locations = [
            {
                "xml": image_xml,
                "position": 0,
                "size": data_size,
                "data": im_data_block,
            }
        ]

        #     Image XISFProperties
        for p_dict in image_metadata.get("XISFProperties", {}).values():
            if attached_block := XISF._insert_property(image_xml, p_dict, max_inline_blk_sz):
                attached_blocks_locations.append(attached_block)

        #   File Metadata
        metadata_xml = ET.SubElement(xisf_header_xml, "Metadata")
        _update_xisf_metadata(creator_app, blk_sz, max_inline_blk_sz, codec_str, level)
        for property_dict in xisf_metadata.values():
            if attached_block := XISF._insert_property(
                metadata_xml, property_dict, max_inline_blk_sz
            ):
                attached_blocks_locations.append(attached_block)

        # Checksum every data block that has been written to the header, now that
        # the image and all the properties are assembled. Adding the attribute
        # changes the header size, so it is done before the provisional header
        # size is measured below.
        checksum_algorithms = _add_checksums(
            xisf_header_xml, attached_blocks_locations, checksum_algorithm
        )
        if checksum_algorithms:
            # If the unit contains data blocks with checksums, this property
            # should enumerate the applied algorithms (spec 11.2). It is added
            # after the checksums, since it is a String property serialized as
            # character contents rather than as a data block.
            ET.SubElement(
                metadata_xml,
                "Property",
                {
                    "id": "XISF:ChecksumAlgorithms",
                    "type": "String",
                },
            ).text = ",".join(sorted(checksum_algorithms))

        # Header provisional size (without attachment positions)
        xisf_header = XISF._serialize_header(xisf_header_xml)
        header_provisional_sz = (
            len(XISF._signature) + XISF._headerlength_len + len(xisf_header) + XISF._reserved_len
        )

        # Update location for every block in attached_blocks_locations
        _compute_attached_positions(header_provisional_sz, attached_blocks_locations)

        with open(fname, "wb") as f:
            # Write XISF signature
            f.write(XISF._signature)

            xisf_header = XISF._serialize_header(xisf_header_xml)
            headerlength = len(xisf_header)
            # Write header length
            f.write(headerlength.to_bytes(XISF._headerlength_len, byteorder="little"))

            # Write reserved field
            reserved_field = _zero_pad(XISF._reserved_len)
            f.write(reserved_field)

            # Write header
            f.write(xisf_header)

            # Write data blocks
            for b in attached_blocks_locations:
                pos, data_block = b["position"], b["data"]
                f.write(_zero_pad(pos - f.tell()))
                assert f.tell() == pos
                f.write(data_block)
            bytes_written = f.tell()

        return bytes_written, codec_str

    # __/ Auxiliary functions to handle XISF attributes \________

    # Process property attributes and convert to dict
    def _process_property(self, p_et):
        p_dict = p_et.attrib.copy()

        if p_dict["type"] == "TimePoint":
            # Timepoint 'value' attribute already set (as str)
            # TODO: convert to datetime?
            pass
        elif p_dict["type"] == "String":
            p_dict["value"] = p_et.text
            if "location" in p_dict:
                # Process location and compression attributes to find data block
                self._process_location_compression(p_dict)
                p_dict["value"] = self._read_data_block(p_dict, p_et).decode("utf-8")
        elif p_dict["type"] == "Boolean":
            p_dict["value"] = self._parse_boolean(p_dict)
        elif self._is_vector_or_matrix(p_dict["type"]):
            # A Vector or Matrix property shall not have a value attribute (spec 11.1.8/11.1.9),
            # so it must be tested before the scalar fallback below. The type is
            # resolved first, since an alternate name need not contain the suffix
            # that identifies it, as ByteArray does not.
            canonical = self._canonical_vector_matrix_type(p_dict["type"])
            if "value" in p_et.attrib:
                warnings.warn(
                    f"{canonical} property {p_dict['id']} has a forbidden value"
                    f" attribute, ignoring it",
                    XISFWarning,
                )
            p_dict["dtype"] = self._parse_vector_matrix_dtype(p_dict["type"])
            if canonical.endswith("Vector"):
                p_dict["length"] = self._require_int_attr(p_dict, "length", "11.1.8")
                self._process_location_compression(p_dict)
                raw_data = self._read_data_block(p_dict, p_et)
                p_dict["value"] = np.frombuffer(
                    raw_data, dtype=p_dict["dtype"], count=p_dict["length"]
                )
            else:
                p_dict["rows"] = self._require_int_attr(p_dict, "rows", "11.1.9")
                p_dict["columns"] = self._require_int_attr(p_dict, "columns", "11.1.9")
                length = p_dict["rows"] * p_dict["columns"]
                self._process_location_compression(p_dict)
                raw_data = self._read_data_block(p_dict, p_et)
                p_dict["value"] = np.frombuffer(
                    raw_data, dtype=p_dict["dtype"], count=length
                ).reshape((p_dict["rows"], p_dict["columns"]))
        elif "value" in p_et.attrib:
            # Scalars (Float64, UInt32, etc.) and Complex*
            p_dict["value"] = ast.literal_eval(p_dict["value"])
        else:
            warnings.warn(
                f"Unsupported Property type {p_dict['type']}: {p_et}",
                XISFWarning,
            )
            p_dict = False

        return p_dict

    @staticmethod
    def _parse_boolean(p_dict):
        """Return a Boolean property value as a Python bool.

        A serialization of a Boolean value as plain text shall be one of the
        words true and false, and decoders shall also accept the integers 1 and
        0 as serializations of true and false, respectively (section 8.3.4).
        Leading and trailing white space is irrelevant and must be ignored
        (section 8.3.5).

        The spec does not state whether the words are case-sensitive, so any
        casing is accepted here. This is a superset of the defined forms and
        keeps files written by other implementations, or by earlier versions of
        this package, which serialized True as "True", readable.
        """
        raw = p_dict["value"].strip()
        lowered = raw.lower()
        if lowered == "true" or raw == "1":
            return True
        if lowered == "false" or raw == "0":
            return False
        raise XISFError(
            f"Property {p_dict.get('id', '<unknown>')} of type Boolean has a"
            f" malformed value {raw!r}: expected 'true' or 'false', or the"
            f" integers 1 or 0 (required by the XISF 1.0 spec, section 8.3.4)"
        )

    @staticmethod
    def _require_int_attr(p_dict, name, spec_section):
        """Return a mandatory unsigned integer attribute as an int.

        The spec declares these attributes mandatory, so a missing one is
        unrecoverable: without the component count there is no way to know how
        much of the data block belongs to the property. A malformed value is
        equally unrecoverable, since it cannot be interpreted.
        """
        prop_id = p_dict.get("id", "<unknown>")
        if name not in p_dict:
            raise XISFError(
                f"Property {prop_id} of type {p_dict['type']} is missing its mandatory"
                f" '{name}' attribute (required by the XISF 1.0 spec, section"
                f" {spec_section})"
            )
        try:
            return int(p_dict[name])
        except (TypeError, ValueError) as e:
            raise XISFError(
                f"Property {prop_id} has a malformed '{name}' attribute:"
                f" {p_dict[name]!r} is not an integer (required by the XISF 1.0"
                f" spec, section {spec_section})"
            ) from e

    @staticmethod
    def _require_location(p_dict):
        """Return a mandatory location attribute, parsed.

        A Vector or Matrix shall have a location attribute (spec 11.1.8, 11.1.9),
        and its value is serialized as an XISF data block. Without it there is no
        data block to read, so the property cannot be decoded.
        """
        if "location" not in p_dict:
            raise XISFError(
                f"Property {p_dict.get('id', '<unknown>')} of type {p_dict['type']} is"
                f" missing its mandatory 'location' attribute, so its data block"
                f" cannot be found (required by the XISF 1.0 spec, section 11.1.8"
                f" and 11.1.9)"
            )
        return XISF._parse_location(p_dict["location"])

    @staticmethod
    def _process_location_compression(p_dict):
        p_dict["location"] = XISF._require_location(p_dict)
        if "compression" in p_dict:
            p_dict["compression"] = XISF._parse_compression(p_dict["compression"])
            if "subblocks" in p_dict:
                p_dict["subblocks"] = XISF._parse_subblocks(p_dict["subblocks"])

    # Insert XISF properties in the XML tree
    @staticmethod
    def _insert_property(parent, p_dict, max_inline_block_size):
        # TODO ignores optional attributes (format, comment)
        scalars = ["Int", "Byte", "Short", "Float", "Boolean", "TimePoint"]

        if XISF._is_vector_or_matrix(p_dict["type"]):
            # Vectors and matrices are tested before the scalars, because a type
            # name is not a reliable discriminator: the alternate name ByteArray
            # is a vector, and it contains "Byte", which is a scalar element type.
            # The type is resolved here so that an alternate name is serialized
            # under its canonical name, which is unambiguous to read back.
            p_type = XISF._canonical_vector_matrix_type(p_dict["type"])
            data = p_dict["value"]
            sz = data.nbytes
            if p_type.endswith("Matrix"):
                # A matrix is serialized as a sequence of its elements in row
                # order (spec 11.1.9), which is the memory order of the array as
                # it is stored, so the bytes are taken as they are
                shape_attrs = {
                    "rows": str(data.shape[0]),
                    "columns": str(data.shape[1]),
                }
            else:
                shape_attrs = {"length": str(data.size)}
            if sz > max_inline_block_size:
                # Attach the property as a data block (position pending)
                # TODO ignores compression
                xml = ET.SubElement(
                    parent,
                    "Property",
                    {
                        "id": p_dict["id"],
                        "type": p_type,
                        **shape_attrs,
                        "location": XISF._to_location(("attachment", "", sz)),
                    },
                )
                return {"xml": xml, "location": 0, "size": sz, "data": data}
            else:
                # Inline data block (assuming base64)
                ET.SubElement(
                    parent,
                    "Property",
                    {
                        "id": p_dict["id"],
                        "type": p_type,
                        **shape_attrs,
                        "location": XISF._to_location(("inline", "base64")),
                    },
                ).text = str(base64.b64encode(data.tobytes()), "ascii")
        elif any(t in p_dict["type"] for t in scalars):
            # scalars and TimePoint
            # TODO add check for scalar or TimePoint
            # The Boolean literals are lowercase in the spec (section 11.1.4),
            # but str(True) is "True", so they are formatted explicitly.
            if p_dict["type"] == "Boolean":
                value = "true" if p_dict["value"] else "false"
            else:
                value = str(p_dict["value"])
            ET.SubElement(
                parent,
                "Property",
                {
                    "id": p_dict["id"],
                    "type": p_dict["type"],
                    "value": value,
                },
            )
        elif p_dict["type"] == "String":
            text = str(p_dict["value"])
            sz = len(text.encode("utf-8"))
            if sz > max_inline_block_size:
                # Attach string as data block (position pending)
                # TODO ignores compression
                xml = ET.SubElement(
                    parent,
                    "Property",
                    {
                        "id": p_dict["id"],
                        "type": p_dict["type"],
                        "location": XISF._to_location(("attachment", "", sz)),
                    },
                )
                return {"xml": xml, "location": 0, "size": sz, "data": text.encode()}
            else:
                # string directly as child (no 'location' attribute)
                ET.SubElement(
                    parent,
                    "Property",
                    {
                        "id": p_dict["id"],
                        "type": p_dict["type"],
                    },
                ).text = text
        else:
            warnings.warn(
                f"Skipping unsupported property {p_dict}",
                XISFWarning,
            )

        return False

    # Insert FITS Keywords in the XML tree
    @staticmethod
    def _insert_fitskeyword(image_xml, keyword_name, keyword_values):
        XISF._validate_fits_keyword_name(keyword_name, writing=True)
        for entry in keyword_values:
            ET.SubElement(
                image_xml,
                "FITSKeyword",
                {
                    "name": keyword_name,
                    "value": XISF._fits_keyword_value(keyword_name, entry),
                    "comment": XISF._fits_keyword_comment(keyword_name, entry),
                },
            )

    # Keywords that have no value of their own, whose value attribute must
    # therefore be an empty string rather than a meaningful value (section 11.6.1)
    _fits_keywords_without_value = ("HISTORY", "COMMENT")

    # The regular expression an Image element id must satisfy (section 11.5.2).
    # Unlike a property identifier, it admits no namespace separator.
    _image_id_re = re.compile(r"[_a-zA-Z][_a-zA-Z0-9]*")

    @staticmethod
    def _validate_fits_keyword_name(name, writing):
        """Check a FITS keyword name against the FITS standard, as quoted in 11.6.1.

        A keyword name shall be a left justified, space-filled ASCII string with
        no embedded spaces, in which all digits 0-9 and the upper case Latin
        letters A-Z are permitted, together with the underscore and the hyphen;
        lower case characters shall not be used. In FITSKeyword elements names
        must not be padded with space characters.

        Args:
            name: the keyword name to check.
            writing: True when encoding, False when decoding. An encoder shall
                generate only conforming units, so an invalid name is an error.
                A decoder must keep the rest of the unit accessible, so an
                invalid name is reported as a warning and sanitized instead.

        Returns:
            The name to use. When writing this is the name unchanged. When
            reading it is a sanitized name that conforms to the above, or the
            original name if it cannot be repaired.
        """
        if not isinstance(name, str):
            name = str(name)
        if XISF._is_valid_fits_keyword_name(name):
            return name

        reason = (
            f"{name!r} is not a valid FITS keyword name: names shall be at most"
            f" 8 characters long, shall not be padded with spaces, and shall"
            f" contain only the digits 0-9, the upper case letters A-Z, the"
            f" underscore and the hyphen (required by the XISF 1.0 spec,"
            f" section 11.6.1)"
        )
        if writing:
            raise XISFError(reason)

        # A decoder may not discard a keyword just because it is malformed, so
        # the name is repaired as far as possible and reported.
        sanitized = name.strip().upper()
        sanitized = "".join(
            c if (c.isascii() and (c.isalnum() or c in "_-")) else "_"
            for c in sanitized
        )
        sanitized = sanitized[:8]
        if sanitized and XISF._is_valid_fits_keyword_name(sanitized):
            warnings.warn(
                f"{reason} Reading it as {sanitized!r}", XISFWarning
            )
            return sanitized
        warnings.warn(
            f"{reason} It cannot be repaired, so the keyword is read with the"
            f" name {name!r} unchanged.",
            XISFWarning,
        )
        return name

    @staticmethod
    def _is_valid_fits_keyword_name(name):
        if len(name) > 8 or not name:
            return False
        return all(
            c.isascii() and (c.isdigit() or ("A" <= c <= "Z") or c in "_-")
            for c in name
        )

    # Values of the imageType attribute (spec 11.5.1, Table 12). They are
    # literals, with no alternate names.
    _image_types = (
        "Bias",
        "Dark",
        "Flat",
        "Light",
        "MasterBias",
        "MasterDark",
        "MasterFlat",
        "MasterLight",
        "DefectMap",
        "RejectionMapHigh",
        "RejectionMapLow",
        "BinaryRejectionMapHigh",
        "BinaryRejectionMapLow",
        "SlopeMap",
        "WeightMap",
    )

    @staticmethod
    def _validate_image_type(image_type, dtype):
        """Check an imageType value against Table 12 of spec 11.5.1.

        type-spec shall be one of the literals of Table 12, so anything else
        raises, case included: a value such as 'light' would be written into a
        unit that no conforming decoder could interpret. A binary rejection map
        is an integer image that should be generated as an 8-bit unsigned
        integer image (spec 11.5.1), so any other sample format is written as
        given, but with an XISFWarning.
        """
        if image_type not in XISF._image_types:
            raise XISFError(
                f"Image type {image_type!r} is not a valid imageType value: it"
                f" shall be one of {', '.join(XISF._image_types)}"
                f" (XISF 1.0 spec, section 11.5.1, Table 12)"
            )
        if image_type.startswith("BinaryRejectionMap") and dtype != np.uint8:
            warnings.warn(
                f"A {image_type} image should be generated as an 8-bit unsigned"
                f" integer image (XISF 1.0 spec, section 11.5.1), but the image"
                f" data is {dtype}",
                XISFWarning,
            )

    # Values of the colorSpace attribute (spec 11.5.2, Table 14), each with the
    # number of nominal channels that defines it. Channels beyond the nominal
    # ones are alpha channels (spec 8.5.1).
    _color_spaces = {"Gray": 1, "RGB": 3, "CIELab": 3}

    @staticmethod
    def _validate_color_space(color_space, channels):
        """Check a colorSpace value against Table 14 of spec 11.5.2.

        RGB and CIELab are defined over three nominal channels, so an image with
        fewer cannot be in either and raises. A Gray image of exactly three
        channels is valid, as one nominal channel and two alpha channels (spec
        8.5.1), but it is far more often the metadata of a grayscale image passed
        along with RGB data, so it is written with an XISFWarning.
        """
        if color_space not in XISF._color_spaces:
            raise XISFError(
                f"Color space {color_space!r} is not a valid colorSpace value: it"
                f" shall be one of {', '.join(XISF._color_spaces)}"
                f" (XISF 1.0 spec, section 11.5.2, Table 14)"
            )
        nominal = XISF._color_spaces[color_space]
        if channels < nominal:
            raise XISFError(
                f"The {color_space} color space has {nominal} nominal channels,"
                f" but the image has {channels}"
                f" (XISF 1.0 spec, sections 8.5.1 and 11.5.2)"
            )
        if color_space == "Gray" and channels == 3:
            warnings.warn(
                "colorSpace 'Gray' given for a 3-channel image, which is written"
                " as one grayscale channel and two alpha channels (XISF 1.0 spec,"
                " section 8.5.1). Drop the colorSpace key to write it as RGB.",
                XISFWarning,
            )

    # Values of the orientation attribute (spec 11.5.2): a rotation, applied
    # first, optionally followed by a horizontal flip
    _orientations = ("0", "flip", "90", "90;flip", "-90", "-90;flip", "180", "180;flip")

    @staticmethod
    def _validate_orientation(orientation):
        """Check an orientation value against the literals of spec 11.5.2."""
        if orientation not in XISF._orientations:
            raise XISFError(
                f"Orientation {orientation!r} is not a valid orientation value: it"
                f" shall be one of {', '.join(XISF._orientations)}"
                f" (XISF 1.0 spec, section 11.5.2)"
            )

    _uuid_re = re.compile(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    )

    @staticmethod
    def _image_uuid(value):
        """Return the uuid attribute for an image, as a canonical lowercase string.

        It shall be the plain text, canonical form of a version 4 UUID (spec
        11.5.2), so anything else raises. True generates a new one with
        uuid.uuid4(), which draws from os.urandom(), a high-entropy source. A
        uuid.UUID object is accepted as well as its text.
        """
        if value is True:
            return str(uuid_lib.uuid4())
        if isinstance(value, uuid_lib.UUID):
            parsed = value
        elif isinstance(value, str) and XISF._uuid_re.fullmatch(value):
            parsed = uuid_lib.UUID(value)
        else:
            raise XISFError(
                f"Image uuid {value!r} is not a UUID in canonical form"
                f" (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx), as XISF 1.0 spec, section"
                f" 11.5.2 requires. Pass True to generate one."
            )
        if parsed.version != 4 or parsed.variant != uuid_lib.RFC_4122:
            raise XISFError(
                f"Image uuid {value!r} is not a version 4 UUID, as XISF 1.0 spec,"
                f" section 11.5.2 requires. Pass True to generate one."
            )
        return str(parsed)

    @staticmethod
    def _format_bound(value):
        # Integral values are written without a fractional part, as in "0:1";
        # repr() gives the shortest text that reads back as the same float
        return str(int(value)) if value.is_integer() else repr(value)

    @staticmethod
    def _image_bounds(bounds, dtype):
        """Return the bounds attribute for an image of the given dtype, or None.

        bounds is the 'lower:upper' text of the attribute (as the reader returns
        it), a (lower, upper) pair of numbers, or None. The attribute is required
        for floating point images (spec 11.5.1), so [0, 1] is assumed for them
        when none is given. An integer image has the default range [0, 2^k - 1],
        for which bounds should not be specified, so it is omitted in that case.
        The lower bound is the black point and the upper bound the white point,
        so they shall be finite and lower < upper.
        """
        is_float = dtype.kind == "f"
        if bounds is None:
            return "0:1" if is_float else None
        try:
            if isinstance(bounds, str):
                parts = bounds.split(":")
                if len(parts) != 2:
                    raise ValueError
                lower, upper = (float(part) for part in parts)
            else:
                lower, upper = bounds
                lower, upper = float(lower), float(upper)
        except (TypeError, ValueError):
            raise XISFError(
                f"Image bounds {bounds!r} shall be 'lower:upper' or a (lower, upper)"
                f" pair of numbers (XISF 1.0 spec, section 11.5.1)"
            ) from None
        if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
            raise XISFError(
                f"Image bounds {bounds!r} shall be finite, with the lower bound (the"
                f" black point) below the upper bound (the white point) (XISF 1.0"
                f" spec, section 11.5.1)"
            )
        if not is_float and (lower, upper) == (0.0, float(2 ** (8 * dtype.itemsize) - 1)):
            return None
        return f"{XISF._format_bound(lower)}:{XISF._format_bound(upper)}"

    @staticmethod
    def _validate_image_id(image_id):
        """Check an Image element id against the expression quoted in 11.5.2.

        The id attribute is optional, but when it is present image-id shall be a
        sequence of ASCII characters satisfying [_a-zA-Z][_a-zA-Z0-9]*. The
        expression admits neither spaces nor the colon used to delimit
        namespaces in property identifiers, and it requires the first character
        to be a letter or an underscore.

        Unlike a property identifier, there is nothing to repair here: every
        character outside the expression is equally unusable, and any
        substitution would invent an identifier the caller did not ask for. An
        encoder shall generate only conforming units, so this raises.

        Uniqueness within the XISF unit, also required by 11.5.2, is not checked
        here: write() serializes a single Image element, and the reader returns
        the images in document order rather than keyed by id, so a unit written
        by this module cannot violate it.
        """
        if isinstance(image_id, str) and XISF._image_id_re.fullmatch(image_id):
            return
        raise XISFError(
            f"Image id {image_id!r} is not a valid XISF image identifier:"
            f" identifiers shall be ASCII characters matching"
            f" [_a-zA-Z][_a-zA-Z0-9]*, so they shall start with a letter or an"
            f" underscore and shall contain neither spaces nor colons"
            f" (required by the XISF 1.0 spec, section 11.5.2)"
        )

    @staticmethod
    def _fits_keyword_value(keyword_name, entry):
        """Return the value attribute of a FITSKeyword element.

        The value and the comment of a FITSKeyword element are mandatory, but a
        missing one is recoverable: the keyword is still meaningful, so an empty
        string is written in its place and the omission is reported. The
        keywords HISTORY and COMMENT have no value of their own, whose value
        attribute must be an empty string, so a missing value is expected there
        and is not reported.
        """
        value = entry.get("value") if isinstance(entry, dict) else None
        if value is None:
            if keyword_name not in XISF._fits_keywords_without_value:
                XISF._warn_fits_keyword(
                    keyword_name,
                    "value",
                    "the value attribute is mandatory, so an empty string is used",
                )
            return ""
        if not isinstance(value, str):
            return str(value)
        return value

    @staticmethod
    def _fits_keyword_comment(keyword_name, entry):
        """Return the comment attribute of a FITSKeyword element.

        As with the value, a missing mandatory comment is recovered with an
        empty string and reported, since the keyword itself is still useful.
        """
        comment = entry.get("comment") if isinstance(entry, dict) else None
        if comment is None:
            XISF._warn_fits_keyword(
                keyword_name,
                "comment",
                "the comment attribute is mandatory, so an empty string is used",
            )
            return ""
        if not isinstance(comment, str):
            return str(comment)
        return comment

    @staticmethod
    def _warn_fits_keyword(keyword_name, attribute, consequence):
        warnings.warn(
            f"FITSKeyword {keyword_name!r} has no {attribute} attribute:"
            f" {consequence} (the XISF 1.0 spec, section 11.6.1, makes it"
            f" mandatory)",
            XISFWarning,
        )

    # Returns image geometry as a tuple, e.g. (x, y, channels) for a 2-D image
    @staticmethod
    def _parse_geometry(g):
        geometry = tuple(map(int, g.split(":")))
        if len(geometry) < 2:
            # geometry is dim1:...:dimN:channel-count with N >= 1, so a valid
            # geometry has at least one dimension plus the channel count
            raise XISFError(
                f"Invalid geometry {g!r}: expected dim1:...:dimN:channel-count"
                f" with N >= 1 (spec 11.5.1)"
            )
        if 0 in geometry:
            # every dimi item shall be greater than zero (spec 11.5.1)
            raise XISFError(
                f"Invalid geometry {g!r}: every dimension and the channel count"
                f" shall be greater than zero (spec 11.5.1)"
            )
        return geometry

    # Returns ("attachment", position, size), ("inline", encoding) or ("embedded")
    @staticmethod
    def _parse_location(l):
        ll = l.split(":")
        if ll[0] not in ["inline", "embedded", "attachment"]:
            raise NotImplementedError(f"Data block location type '{ll[0]}' not implemented")
        return (ll[0], int(ll[1]), int(ll[2])) if ll[0] == "attachment" else ll

    # Serialize location tuple to string, as value for location attribute
    @staticmethod
    def _to_location(location_tuple):
        return ":".join([str(e) for e in location_tuple])

    # Returns (codec, uncompressed_size, item_size); item_size is None if not
    # using byte shuffling. The standard codecs use the syntaxes
    #   codec:uncompressed-size            (spec 10.6.4 and following)
    #   codec+sh:uncompressed-size:item-size
    # where both values are plain text representations of unsigned integers.
    # The parameters of a codec this library does not implement are
    # algorithm-dependent (spec 10.6), so they are left uninterpreted: the
    # decoder reports the block as unavailable when it is read, while the rest
    # of the unit stays accessible (spec 7).
    @staticmethod
    def _parse_compression(c):
        codec, sep, parameters = c.partition(":")
        if not sep or not codec or not parameters:
            raise XISFError(
                f"Malformed compression attribute '{c}': it shall have the form"
                f" 'codec:parameters' (XISF 1.0 spec, section 10.6)"
            )
        if not codec.startswith(XISF._compression_codecs):
            return (codec, None, None)

        shuffled = codec.endswith("+sh")
        parts = parameters.split(":")
        if len(parts) != (2 if shuffled else 1):
            form = (
                "codec+sh:uncompressed-size:item-size"
                if shuffled
                else "codec:uncompressed-size"
            )
            raise XISFError(
                f"Malformed compression attribute '{c}': the syntax for codec"
                f" '{codec}' is '{form}' (XISF 1.0 spec, section 10.6)"
            )
        try:
            uncompressed_size = int(parts[0])
            item_size = int(parts[1]) if shuffled else None
        except ValueError:
            raise XISFError(
                f"Malformed compression attribute '{c}': uncompressed-size"
                f"{' and item-size' if shuffled else ''} shall be a plain text"
                f" representation of an unsigned integer (XISF 1.0 spec,"
                f" section 10.6)"
            ) from None
        if uncompressed_size < 0:
            raise XISFError(
                f"Malformed compression attribute '{c}': uncompressed-size shall"
                f" be an unsigned integer (XISF 1.0 spec, section 10.6)"
            )
        if item_size is not None and item_size <= 0:
            raise XISFError(
                f"Malformed compression attribute '{c}': item-size shall be a"
                f" positive integer, since it is the length in bytes of a data"
                f" item (XISF 1.0 spec, section 10.6)"
            )
        return (codec, uncompressed_size, item_size)

    # Returns [(compressed_size, uncompressed_size), ...] for the compression
    # subblocks described by a subblocks attribute, in storage order:
    #   subblocks="c1,u1:c2,u2:...:cN,uN" (spec 10.6)
    @staticmethod
    def _parse_subblocks(s):
        subblocks = []
        for token in s.split(":"):
            items = token.split(",")
            try:
                if len(items) != 2:
                    raise ValueError
                c, u = (int(item.strip()) for item in items)
            except ValueError:
                raise XISFError(
                    f"Malformed subblocks attribute '{s}': each subblock shall be"
                    f" described by its compressed and uncompressed lengths in bytes,"
                    f" as 'c,u' (XISF 1.0 spec, section 10.6)"
                ) from None
            if c <= 0 or u <= 0:
                raise XISFError(
                    f"Invalid subblock '{token}' in subblocks attribute '{s}': the"
                    f" lengths of a subblock shall be positive (XISF 1.0 spec,"
                    f" section 10.6)"
                )
            subblocks.append((c, u))
        return subblocks

    # Return equivalent numpy dtype
    # Cryptographic hashing algorithms of spec 10.5 Table 9, mapping every
    # accepted spelling to the hashlib constructor to use. The first key of each
    # pair is the canonical checksum algorithm value, and the second its
    # alternate. SHA-1, SHA-256 and SHA-512 shall be supported by all decoders,
    # and SHA-1 by all encoders claiming support for checksums.
    _checksum_algorithms = {
        "sha-1": "sha1",
        "sha1": "sha1",
        "sha-256": "sha256",
        "sha256": "sha256",
        "sha-512": "sha512",
        "sha512": "sha512",
        "sha3-256": "sha3_256",
        "sha3-512": "sha3_512",
    }
    # hashlib gained sha3_256 and sha3_512 in Python 3.6, but their presence
    # depends on the OpenSSL build, so they are checked rather than assumed.
    _optional_checksum_algorithms = ("sha3-256", "sha3-512")

    @classmethod
    def _parse_checksum(cls, checksum, owner):
        """Parse a checksum attribute into an (algorithm, digest) pair.

        The syntax is 'algorithm:digest' (spec 10.5), where the digest is
        Base16 encoded with lowercase hexadecimal digits.
        """
        algorithm, sep, digest = checksum.partition(":")
        if not sep or not algorithm or not digest:
            raise XISFError(
                f"{owner} has checksum={checksum!r}: the checksum attribute shall"
                f" have the form 'algorithm:digest' (XISF 1.0 spec, section 10.5)"
            )
        if algorithm not in cls._checksum_algorithms:
            raise XISFError(
                f"{owner} declares unknown checksum algorithm {algorithm!r}: the"
                f" supported algorithms are"
                f" {', '.join(sorted(set(cls._checksum_algorithms)))}"
                f" (XISF 1.0 spec, section 10.5)"
            )
        if algorithm in cls._optional_checksum_algorithms and not hasattr(
            hashlib, cls._checksum_algorithms[algorithm]
        ):
            raise XISFError(
                f"{owner} declares checksum algorithm {algorithm!r}, which this"
                f" Python build does not provide"
            )
        return algorithm, digest.lower()

    @staticmethod
    def _validate_checksum_algorithm(algorithm):
        """Normalize the encoder's checksum argument to a canonical algorithm name.

        Accepts True as the spec-recommended SHA-1, and False or None to write no
        checksums at all. The alternate spellings of Table 9 are accepted and
        normalized to their canonical value.
        """
        if algorithm is None or algorithm is False:
            return None
        if algorithm is True:
            # SHA-1 is the recommended general-purpose algorithm (spec 10.5)
            return "sha-1"
        if not isinstance(algorithm, str):
            raise XISFError(
                f"checksum must be a checksum algorithm name, True or False, got"
                f" {type(algorithm).__name__}"
            )
        for canonical, aliases in (
            ("sha-1", ("sha-1", "sha1")),
            ("sha-256", ("sha-256", "sha256")),
            ("sha-512", ("sha-512", "sha512")),
            ("sha3-256", ("sha3-256",)),
            ("sha3-512", ("sha3-512",)),
        ):
            if algorithm in aliases:
                return canonical
        raise XISFError(
            f"unknown checksum algorithm {algorithm!r}: the supported algorithms"
            f" are sha-1, sha-256, sha-512, sha3-256 and sha3-512 (XISF 1.0 spec,"
            f" section 10.5)"
        )

    @classmethod
    def _compute_checksum(cls, algorithm, data):
        """Compute the Base16 digest of a serialized data block.

        The digest is taken over the block as it is serialized, which for inline
        and embedded blocks is the decoded binary data rather than its Base64 or
        Base16 text (spec 10.5), and for a compressed block is the compressed data
        (spec 10.6.1). Message digests are Base16 encoded with lowercase
        hexadecimal digits.
        """
        digest = hashlib.new(cls._checksum_algorithms[algorithm], data).hexdigest()
        return digest.lower()

    @staticmethod
    def _dtype_for_byte_order(dtype, byte_order):
        """Return the dtype to interpret a serialized block with.

        The byteOrder attribute declares the endianness of a data block, and
        little-endian is assumed when it is absent (spec 10.4). A baseline
        decoder shall read data blocks in both byte orders (spec 7.2).

        The returned dtype is the one that correctly interprets the serialized
        bytes, which is the explicit byte order of the block. It differs from
        the native-order dtype exactly when the block has to be byte-swapped,
        which read_image then does so the caller always gets a native-order
        array. Endianness is immaterial for single-byte sample formats, where
        the block order and the native order are the same dtype.
        """
        if byte_order not in ("little", "big"):
            raise XISFError(
                f"Image declares byteOrder={byte_order!r}: the byteOrder"
                f" attribute must be either 'big' or 'little' (XISF 1.0 spec,"
                f" section 10.4)"
            )
        if byte_order == "little" or dtype.itemsize == 1:
            return dtype
        return dtype.newbyteorder(">" if byte_order == "big" else "<")

    @staticmethod
    def _parse_sampleFormat(s):
        # Translate alternate names to "canonical" type names
        alternate_names = {
            'Byte': 'UInt8',
            'Short': 'Int16',
            'UShort': 'UInt16',
            'Int': 'Int32',
            'UInt': 'UInt32',
            'Float': 'Float32',
            'Double': 'Float64',
        }
        try:
            s = alternate_names[s]
        except KeyError:
            pass

        _dtypes = {
            "UInt8": np.dtype("uint8"),
            "UInt16": np.dtype("uint16"),
            "UInt32": np.dtype("uint32"),
            "Float32": np.dtype("float32"),
            "Float64": np.dtype("float64"),
        }
        try:
            return _dtypes[s]
        except:
            raise NotImplementedError(f"sampleFormat {s} not implemented")

    # Return XISF data type from numpy dtype
    @staticmethod
    def _get_sampleFormat(dtype):
        _sampleFormats = {
            "uint8": "UInt8",
            "uint16": "UInt16",
            "uint32": "UInt32",
            "float32": "Float32",
            "float64": "Float64",
        }
        try:
            return _sampleFormats[dtype.name]
        except:
            raise NotImplementedError(f"sampleFormat for {dtype} not implemented")

    # Alternate type names of the vector and matrix properties, mapping each of
    # them to its canonical name (spec 8.4.4.5 Table 7 and 8.4.4.6 Table 8). The
    # canonical name of a vector or matrix is the element type followed by the
    # "Vector" or "Matrix" suffix, and every other type of those tables has no
    # alternate name. This has to be resolved before the type of a property can
    # be classified, because an alternate name does not necessarily contain the
    # suffix that identifies it: ByteArray is a vector, not a matrix.
    _vector_matrix_alternate_names = {
        # Vectors, spec 8.4.4.5 Table 7
        "ByteArray": "UI8Vector",
        "IVector": "I32Vector",
        "UIVector": "UI32Vector",
        "Vector": "F64Vector",
        # Matrices, spec 8.4.4.6 Table 8
        "ByteMatrix": "UI8Matrix",
        "IMatrix": "I32Matrix",
        "UIMatrix": "UI32Matrix",
        "Matrix": "F64Matrix",
    }

    # Element types of the vector and matrix properties, and the numpy dtype of
    # each one that this package implements. Tables 7 and 8 declare the same
    # element types for vectors and matrices. Support for the 128-bit types is
    # optional and is not implemented here; they are listed separately below so
    # that they are still recognized as vectors and matrices.
    _vector_matrix_dtypes = {
        "I8": np.dtype("int8"),
        "UI8": np.dtype("uint8"),
        "I16": np.dtype("int16"),
        "UI16": np.dtype("uint16"),
        "I32": np.dtype("int32"),
        "UI32": np.dtype("uint32"),
        "I64": np.dtype("int64"),
        "UI64": np.dtype("uint64"),
        "F32": np.dtype("float32"),
        "F64": np.dtype("float64"),
        "C32": np.dtype("csingle"),
        "C64": np.dtype("cdouble"),
    }
    _vector_matrix_prefixes_128 = frozenset(
        {"I128", "UI128", "F128", "C128"}
    )
    _vector_prefixes = frozenset(_vector_matrix_dtypes) | _vector_matrix_prefixes_128
    _matrix_prefixes = _vector_prefixes

    @classmethod
    def _canonical_vector_matrix_type(cls, type_name):
        """Resolve a vector or matrix property type to its canonical name.

        Returns None for any other type, so that the caller can classify the
        property without having to guess from the spelling of its name. The
        128-bit types of Tables 7 and 8 are not in the table below, so they
        resolve to their canonical name and are then reported as unsupported.
        """
        return cls._vector_matrix_alternate_names.get(type_name, type_name)

    @classmethod
    def _is_vector_or_matrix(cls, type_name):
        """Whether a property type names a vector or a matrix property.

        Classified from the canonical name of the type, so that an alternate
        name is recognized as well. A name is one only if it is an element type
        of Tables 7 and 8 followed by the matching suffix, so a name that merely
        ends with the suffix is not enough. The 128-bit element types are
        included, since they are vectors and matrices that this package does not
        implement; classifying them here is what makes them fail as an
        unimplemented data type rather than as an unknown property type.
        """
        canonical = cls._canonical_vector_matrix_type(type_name)
        for suffix, prefixes in (("Vector", cls._vector_prefixes), ("Matrix", cls._matrix_prefixes)):
            if canonical.endswith(suffix):
                return canonical[: -len(suffix)] in prefixes
        return False

    @classmethod
    def _parse_vector_matrix_dtype(cls, type_name):
        """Return the numpy dtype of a vector or matrix property type."""
        type_name = cls._canonical_vector_matrix_type(type_name)
        # removes the "Vector" and "Matrix" suffixes
        type_prefix = type_name[:-6]
        try:
            return cls._vector_matrix_dtypes[type_prefix]
        except KeyError:
            raise NotImplementedError(
                f"data type {type_name} not implemented"
            ) from None


    # __/ Auxiliary functions for compression/shuffling \________

    # Un-byteshuffling implementation based on numpy
    @staticmethod
    def _unshuffle(d, item_size):
        a = np.frombuffer(d, dtype=np.dtype("uint8"))
        a = a.reshape((item_size, -1))
        return np.transpose(a).tobytes()

    # Byteshuffling implementation based on numpy
    @staticmethod
    def _shuffle(d, item_size):
        a = np.frombuffer(d, dtype=np.dtype("uint8"))
        a = a.reshape((-1, item_size))
        return np.transpose(a).tobytes()

    # Exceptions raised by the codecs when their input is not valid compressed data
    _codec_errors = (zlib.error, lz4.block.LZ4BlockError, zstandard.ZstdError)

    # LZ4/zlib/zstd decompression of a single compression subblock. The output
    # is never much larger than expected_size, so that a corrupt or malicious
    # subblock cannot exhaust memory, but it can still differ from it (lz4 can
    # return fewer bytes), so callers must check the length of the result.
    @staticmethod
    def _decompress_subblock(codec, data, expected_size):
        if codec.startswith("lz4"):
            return lz4.block.decompress(data, uncompressed_size=expected_size)
        if codec.startswith("zstd"):
            # A frame that declares its content size is decompressed to that
            # size, whatever max_output_size says, so it is checked first
            declared = zstandard.frame_content_size(data)
            if declared != -1 and declared != expected_size:
                raise zstandard.ZstdError(
                    f"the frame declares a content size of {declared} bytes"
                )
            return zstandard.decompress(data, max_output_size=expected_size)
        # One byte more than expected is enough to detect a longer stream
        decompressor = zlib.decompressobj()
        decompressed = decompressor.decompress(data, expected_size + 1)
        if len(decompressed) <= expected_size and not decompressor.eof:
            raise zlib.error("incomplete or truncated stream")
        return decompressed

    # LZ4/zlib/zstd decompression
    @staticmethod
    def _decompress(data, elem, threads=None):
        # (codec, uncompressed-size, item-size); item-size is None if not using byte shuffling
        codec, uncompressed_size, item_size = elem["compression"]

        # The failure is reported against the object that owns the block, so
        # that the user can tell which one is unavailable while the rest of
        # the XISF unit stays accessible (spec 7)
        kind = elem.get("type") and "Property" or "Image"
        owner = f"{kind} {elem.get('id', '<unknown>')}"
        if not codec.startswith(XISF._compression_codecs):
            raise NotImplementedError(
                f"{owner} is not supported: "
                f"unimplemented compression codec {codec}"
            )

        # A compressed data block without a subblocks attribute is equivalent to
        # a single subblock with the length of the block and the uncompressed
        # size of its compression attribute (spec 10.6.1)
        subblocks = elem.get("subblocks") or [(len(data), uncompressed_size)]
        if sum(c for c, _ in subblocks) != len(data):
            raise XISFError(
                f"{owner} has an invalid compressed data block: its subblocks"
                f" attribute declares {sum(c for c, _ in subblocks)} bytes of"
                f" compressed data, but the block has {len(data)} bytes"
                f" (XISF 1.0 spec, section 10.6)"
            )
        if sum(u for _, u in subblocks) != uncompressed_size:
            raise XISFError(
                f"{owner} has an invalid compressed data block: its subblocks"
                f" attribute declares {sum(u for _, u in subblocks)} bytes of"
                f" uncompressed data, but its compression attribute declares"
                f" {uncompressed_size} (XISF 1.0 spec, section 10.6)"
            )

        # Subblocks are stored contiguously, in the order given by the subblocks
        # attribute, and each one is compressed independently (spec 10.6), so
        # they are decompressed in parallel. The codec libraries release the GIL.
        view = memoryview(data)
        pieces = []
        offset = 0
        for i, (c, u) in enumerate(subblocks):
            pieces.append((i, c, u, view[offset:offset + c]))
            offset += c
        n = len(subblocks)

        def _decode(piece):
            i, c, u, stored = piece
            if c == u:
                # An uncompressed subblock stores its data unmodified (spec
                # 10.6.1). Encoders implementing earlier revisions of the spec
                # could also generate compressed subblocks of this length, so a
                # decoder may try to decompress the subblock first, and use the
                # result only if it has exactly the expected length; otherwise
                # the subblock is read as uncompressed data.
                #
                # That is only attempted for zlib and zstd, whose formats reject
                # unrelated data (a zlib stream has a header check and an Adler-32
                # checksum, a zstd frame a magic number). The LZ4 block format has
                # no integrity check, and a short uncompressed subblock can be a
                # valid LZ4 stream of exactly its own length (PixInsight stores
                # every subblock shorter than 64 bytes uncompressed), so LZ4
                # subblocks of equal lengths are always copied, as PixInsight does.
                chunk = None
                if not codec.startswith("lz4"):
                    try:
                        chunk = XISF._decompress_subblock(codec, stored, u)
                    except XISF._codec_errors:
                        pass
                return chunk if chunk is not None and len(chunk) == u else stored
            else:
                # Every other subblock shall be decompressed, including those
                # longer than their uncompressed data, which encoders implementing
                # earlier revisions could generate, and it shall decompress to
                # exactly its uncompressed length (spec 10.6.1)
                try:
                    chunk = XISF._decompress_subblock(codec, stored, u)
                except XISF._codec_errors as e:
                    raise XISFError(
                        f"{owner} has an invalid compressed data block: subblock"
                        f" {i + 1} of {n} cannot be decompressed"
                        f" with the {codec} codec: {e}"
                    ) from e
                if len(chunk) != u:
                    raise XISFError(
                        f"{owner} has an invalid compressed data block: subblock"
                        f" {i + 1} of {n} decompresses to"
                        f" {len(chunk)} bytes instead of its uncompressed length of"
                        f" {u} bytes (XISF 1.0 spec, section 10.6.1)"
                    )
                return chunk

        if threads is None:
            threads = os.cpu_count() or 1
        threads = min(threads, n)
        if threads > 1:
            # map() returns the results in storage order and re-raises the
            # exception of the first subblock that failed, as a serial loop would
            with ThreadPoolExecutor(max_workers=threads) as executor:
                chunks = list(executor.map(_decode, pieces))
        else:
            chunks = [_decode(piece) for piece in pieces]
        data = b"".join(chunks)

        # Byte shuffling is applied to the entire data block before its division
        # into subblocks, so it is reversed after all subblocks have been
        # decompressed and concatenated (spec 10.6)
        if item_size:  # using byte-shuffling
            data = XISF._unshuffle(data, item_size)

        return data

    @staticmethod
    def _compression_level_property(codec_str, level=None):
        """Return the XISF:CompressionLevel value for a compressed block.

        The property is a codec-independent compression level in the range
        1..100, where 1 means minimum and 100 maximum compression (spec 11.4.1).
        Each codec defines its own native level range, which is mapped linearly
        onto that scale: zlib 0..9, lz4hc 1..12 and zstd 1..22.

        Args:
            codec_str: value of the compression attribute, i.e., the codec name
              optionally followed by the '+sh' byte-shuffling modifier (spec
              11.4.1, e.g. 'zstd+sh,lz4hc')
            level: codec-native level, or None for the codec default

        Returns:
            The abstract 1..100 level, or None for lz4, which has no level.
        """
        base_codec = codec_str.partition("+")[0]
        if base_codec not in XISF._compression_def_level:
            raise NotImplementedError(f"Unimplemented compression codec {base_codec}")
        if base_codec == "lz4":
            # lz4 (fast mode) has no compression level, only an acceleration
            # factor with no equivalent on the abstract scale, so no level is
            # reported rather than an arbitrary one.
            return None
        native_level = level if level is not None else XISF._compression_def_level[base_codec]
        min_level, max_level = XISF._compression_level_range[base_codec]
        abstract_level = 1 + round((native_level - min_level) * 99 / (max_level - min_level))
        return min(100, max(1, abstract_level))

    # LZ4/zlib/zstd compression of a single compression subblock (or of a whole
    # block written without subblocks). data is any bytes-like object, so that
    # subblocks can be passed as memoryview slices of the block without copying.
    # The three codec libraries release the GIL while compressing, which is what
    # lets subblocks be compressed in parallel by a thread pool.
    @staticmethod
    def _compress_subblock(data, codec, level=None):
        if codec == "lz4hc":
            level = level if level is not None else XISF._compression_def_level["lz4hc"]
            return lz4.block.compress(
                data, mode="high_compression", compression=level, store_size=False
            )
        if codec == "lz4":
            return lz4.block.compress(data, store_size=False)
        if codec == "zstd":
            level = level if level is not None else XISF._compression_def_level["zstd"]
            # One Zstandard frame per compression subblock (spec 10.6.10)
            return zstandard.compress(data, level=level)
        if codec == "zlib":
            level = level if level is not None else XISF._compression_def_level["zlib"]
            return zlib.compress(data, level=level)
        raise NotImplementedError(f"Unimplemented compression codec {codec}")

    # LZ4/zlib/zstd compression of a whole block, without subblocks
    @staticmethod
    def _compress(data, codec, level=None, shuffle=False, itemsize=None):
        data = XISF._shuffle(data, itemsize) if shuffle else data
        return XISF._compress_subblock(data, codec, level)

    # Largest input the LZ4 block format accepts (LZ4_MAX_INPUT_SIZE). A block
    # or subblock larger than this cannot be compressed with lz4 or lz4hc.
    _lz4_max_input_size = 0x7E000000

    @staticmethod
    def _validate_subblock_args(codec, subblock_size, threads):
        """Validate the subblock_size and threads arguments of write()."""
        if subblock_size is not None:
            if isinstance(subblock_size, bool) or not isinstance(subblock_size, int):
                raise XISFError(
                    f"subblock_size must be a positive number of bytes or None, got"
                    f" {subblock_size!r}"
                )
            if subblock_size <= 0:
                raise XISFError(
                    f"subblock_size must be a positive number of bytes, got {subblock_size}"
                )
            if codec in ("lz4", "lz4hc") and subblock_size > XISF._lz4_max_input_size:
                raise XISFError(
                    f"subblock_size {subblock_size} exceeds the largest block the {codec}"
                    f" codec can compress ({XISF._lz4_max_input_size} bytes)"
                )
            if threads is not None and (
                isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0
            ):
                raise XISFError(
                    f"threads must be a positive integer or None, got {threads!r}"
                )

    @staticmethod
    def _compress_subblocks(data, codec, level, subblock_size, threads):
        """Divide a (shuffled, if requested) block into subblocks and compress them.

        Every subblock but the last has subblock_size uncompressed bytes. Each
        one is compressed independently, in parallel when threads > 1, and a
        subblock that compression does not shorten is stored unmodified, so that
        every compressed subblock satisfies c < u (spec 10.6.1).

        Returns:
            (stored, lengths): the list of stored subblocks, in storage order, and
            the list of their (compressed, uncompressed) lengths in bytes, which
            is what the subblocks attribute describes (spec 10.6).
        """
        view = memoryview(data)
        pieces = [view[i : i + subblock_size] for i in range(0, len(view), subblock_size)]

        def _store(piece):
            compressed = XISF._compress_subblock(piece, codec, level)
            return compressed if len(compressed) < len(piece) else piece

        if threads is None:
            threads = os.cpu_count() or 1
        threads = min(threads, len(pieces))
        if threads > 1:
            with ThreadPoolExecutor(max_workers=threads) as executor:
                stored = list(executor.map(_store, pieces))
        else:
            stored = [_store(piece) for piece in pieces]

        lengths = [(len(s), len(p)) for s, p in zip(stored, pieces)]
        return stored, lengths
