from __future__ import annotations

import struct


#: Magic-byte signatures, longest first. The MIME type is decided by
#: CONTENT and only then by extension: packages that store an image as
#: `image1.bin` or `.tmp` were refused on the strength of a filename
#: while their first bytes said `\x89PNG` (D4).
_MIME_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"BM", "image/bmp"),
)


def _sniff_mime(data: bytes) -> str | None:
    """The image's MIME type from its magic bytes, or None."""
    for signature, mime in _MIME_SIGNATURES:
        if data.startswith(signature):
            return mime
    return None


def _image_pixel_size(data: bytes, mime: str) -> tuple[int, int] | None:
    if mime == "image/gif":
        # Logical screen descriptor: width, height as little-endian
        # uint16 immediately after the 6-byte signature.
        if len(data) >= 10:
            width, height = struct.unpack("<HH", data[6:10])
            if width and height:
                return width, height
        return None
    if mime == "image/bmp":
        # BITMAPINFOHEADER at offset 14; height is signed and negative
        # for a top-down bitmap, which is a storage order, not a size.
        if len(data) >= 26:
            width, height = struct.unpack("<ii", data[18:26])
            if width and height:
                return abs(width), abs(height)
        return None
    if mime == "image/tiff":
        return _tiff_pixel_size(data)
    if mime == "image/png":
        if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
            width, height = struct.unpack(">II", data[16:24])
            if width and height:
                return width, height
        return None
    # image/jpeg: scan for a start-of-frame marker.
    offset = 2
    while offset + 9 < len(data):
        if data[offset] != 0xFF:
            return None
        marker = data[offset + 1]
        length = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            height, width = struct.unpack(">HH", data[offset + 5:offset + 9])
            if width and height:
                return width, height
            return None
        offset += 2 + length
    return None


def _tiff_pixel_size(data: bytes) -> tuple[int, int] | None:
    """ImageWidth (tag 256) and ImageLength (tag 257) of the first IFD.

    TIFF carries its dimensions in a tag directory rather than a fixed
    header, and the byte order is declared by the file itself, so this
    walks the directory instead of unpacking an offset. Only SHORT and
    LONG tag types occur for these two tags.
    """
    if len(data) < 8:
        return None
    if data[:2] == b"II":
        endian = "<"
    elif data[:2] == b"MM":
        endian = ">"
    else:
        return None
    try:
        offset = struct.unpack(f"{endian}I", data[4:8])[0]
        if offset + 2 > len(data):
            return None
        count = struct.unpack(f"{endian}H", data[offset:offset + 2])[0]
        dimensions: dict[int, int] = {}
        for index in range(count):
            entry = offset + 2 + index * 12
            if entry + 12 > len(data):
                break
            tag, kind = struct.unpack(f"{endian}HH", data[entry:entry + 4])
            if tag not in (256, 257):
                continue
            if kind == 3:  # SHORT
                dimensions[tag] = struct.unpack(
                    f"{endian}H", data[entry + 8:entry + 10])[0]
            elif kind == 4:  # LONG
                dimensions[tag] = struct.unpack(
                    f"{endian}I", data[entry + 8:entry + 12])[0]
        width, height = dimensions.get(256), dimensions.get(257)
        if width and height:
            return width, height
    except struct.error:
        return None
    return None
