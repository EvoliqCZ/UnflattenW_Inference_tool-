from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from unflatten.service.pdf_sandbox import LOCAL_SANDBOX_TAG, PdfSandbox, PdfSandboxFailure
from unflatten.service.policy import load_runtime_policy

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def sandbox() -> PdfSandbox:
    """Use the existing local image; never rebuild or silently accept an old scanner."""
    if os.environ.get("UNFLATTEN_SANDBOX_RUNTIME") != "docker":
        pytest.skip("set UNFLATTEN_SANDBOX_RUNTIME=docker to exercise the local image")
    if os.environ.get("UNFLATTEN_SANDBOX_ALLOW_ROOTFUL") != "1":
        pytest.skip("set UNFLATTEN_SANDBOX_ALLOW_ROOTFUL=1 to opt in to Docker")
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    instance = PdfSandbox(
        policy=load_runtime_policy(),
        image=LOCAL_SANDBOX_TAG,
        runtime="docker",
        allow_rootful=True,
    )
    readiness = instance.readiness()
    assert readiness["ready"] is True, readiness
    return instance


def test_admit_and_raster_uri_annotation_returns_png(sandbox: PdfSandbox, tmp_path: Path) -> None:
    source = _source(tmp_path, "annotated", _one_page_pdf("uri"))
    output = tmp_path / "annotated.png"

    report = sandbox.admit_and_raster(source, output)

    assert report.status == "accepted"
    assert report.annotation_objects > 0
    assert report.javascript_action_objects == 0
    assert (report.raster_width_pixels, report.raster_height_pixels) == (300, 300)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_admit_and_raster_invisible_ocr_returns_identical_visible_png(
    sandbox: PdfSandbox, tmp_path: Path
) -> None:
    visible = _source(tmp_path, "visible", _one_page_pdf("visible"))
    hidden = _source(tmp_path, "hidden", _one_page_pdf("hidden"))
    visible_png = tmp_path / "visible.png"
    hidden_png = tmp_path / "hidden.png"

    sandbox.admit_and_raster(visible, visible_png)
    report = sandbox.admit_and_raster(hidden, hidden_png)

    assert report.status == "accepted"
    assert report.text_visibility == "hidden_proven"
    assert report.hidden_text_objects > 0
    assert hidden_png.read_bytes() == visible_png.read_bytes()


@pytest.mark.parametrize("kind", ["c2pa", "c2pa_capital_filespec"])
def test_admit_and_raster_declared_c2pa_returns_identical_visible_png(
    sandbox: PdfSandbox, tmp_path: Path, kind: str
) -> None:
    visible = _source(tmp_path, "visible", _one_page_pdf("visible"))
    metadata = _source(tmp_path, kind, _one_page_pdf(kind))
    visible_png = tmp_path / "visible.png"
    metadata_png = tmp_path / "metadata.png"

    if kind == "c2pa_capital_filespec":
        # Exercise the real pinned qpdf warning that this narrow metadata
        # exception accepts; arbitrary qpdf warnings must still fail closed.
        image = sandbox.readiness()["image_id"]
        assert isinstance(image, str)
        uid_gid = "65532:65532" if os.getuid() == 0 else f"{os.getuid()}:{os.getgid()}"
        checked = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--cap-drop=all",
                "--security-opt=no-new-privileges",
                "--read-only",
                f"--user={uid_gid}",
                f"--mount=type=bind,src={metadata.resolve()},dst=/input/source.pdf,ro=true",
                "--entrypoint=qpdf",
                image,
                "--json",
                "--json-stream-data=inline",
                "--decode-level=all",
                "/input/source.pdf",
            ],
            capture_output=True,
            check=False,
            timeout=20,
        )
        assert checked.returncode == 3, checked.stderr
        assert b"Embedded file object's type is not /Filespec" in checked.stderr

    sandbox.admit_and_raster(visible, visible_png)
    report = sandbox.admit_and_raster(metadata, metadata_png)

    assert report.status == "accepted"
    assert report.schema_version == "1.2"
    assert report.c2pa_metadata_objects > 0
    assert report.c2pa_metadata_objects == report.attachment_objects
    assert metadata_png.read_bytes() == visible_png.read_bytes()


@pytest.mark.parametrize(
    ("pages", "expected_sizes"),
    [
        ([(72, 144, 0), (144, 72, 0)], [(300, 600), (600, 300)]),
        ([(72, 144, 90)], [(600, 300)]),
    ],
    ids=["mixed-page-sizes", "rotated-90"],
)
def test_admit_and_raster_page_geometry_returns_selected_visual_dimensions(
    sandbox: PdfSandbox,
    tmp_path: Path,
    pages: list[tuple[int, int, int]],
    expected_sizes: list[tuple[int, int]],
) -> None:
    source = _source(tmp_path, "geometry", _geometry_pdf(pages))
    report = sandbox.inspect(source)
    assert report.page_count == len(pages)
    assert len(report.page_geometries) == len(pages)

    for page_index, expected in enumerate(expected_sizes):
        output = tmp_path / f"page-{page_index}.png"
        sandbox.raster(source, report, output, page_index=page_index)
        png = output.read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == expected
        geometry = report.page_geometries[page_index]
        assert (geometry.raster_width_pixels, geometry.raster_height_pixels) == expected


def test_admit_and_raster_oversized_later_page_refuses_before_first_png(
    sandbox: PdfSandbox, tmp_path: Path
) -> None:
    source = _source(tmp_path, "oversized-later", _geometry_pdf([(72, 144, 0), (1441, 72, 0)]))
    output = tmp_path / "first-page.png"

    with pytest.raises(PdfSandboxFailure) as failure:
        sandbox.admit_and_raster(source, output, page_index=0)

    assert failure.value.code == "PDF_PAGE_DIMENSIONS_EXCEEDED"
    assert not output.exists()


@pytest.mark.parametrize(
    ("rotation", "expected_size"),
    [(0, (150, 300)), (90, (300, 150))],
    ids=["cropbox", "cropbox-rotated-90"],
)
def test_admit_and_raster_cropbox_returns_visible_page_dimensions(
    sandbox: PdfSandbox, tmp_path: Path, rotation: int, expected_size: tuple[int, int]
) -> None:
    source = _source(
        tmp_path, "cropped", _geometry_pdf([(72, 144, rotation)], crop_box=(0, 0, 36, 72))
    )
    output = tmp_path / "cropped.png"

    report = sandbox.admit_and_raster(source, output)

    png = output.read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">II", png[16:24]) == expected_size
    assert (report.raster_width_pixels, report.raster_height_pixels) == expected_size
    geometry = report.page_geometries[0]
    assert (geometry.raster_width_pixels, geometry.raster_height_pixels) == expected_size


@pytest.mark.parametrize("page_count", [100, 101])
def test_admit_and_raster_default_page_limit_enforces_boundary(
    sandbox: PdfSandbox, tmp_path: Path, page_count: int
) -> None:
    assert sandbox.policy["max_pdf_pages"] == 100
    source = _source(tmp_path, "pages", _blank_pdf(page_count))
    output = tmp_path / "last-page.png"

    if page_count == 101:
        with pytest.raises(PdfSandboxFailure) as failure:
            sandbox.admit_and_raster(source, output, page_index=page_count - 1)
        assert failure.value.code == "UNSUPPORTED_PAGE_COUNT"
        assert not output.exists()
    else:
        report = sandbox.admit_and_raster(source, output, page_index=page_count - 1)
        assert report.page_count == page_count
        assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    ("kind", "expected_code"),
    [
        ("javascript", "PDF_ACTIVE_CONTENT"),
        ("embedded", "PDF_EMBEDDED_FILE"),
        ("c2pa_mixed_attachment", "PDF_EMBEDDED_FILE"),
    ],
)
def test_admit_and_raster_unsafe_pdf_returns_typed_refusal(
    sandbox: PdfSandbox, tmp_path: Path, kind: str, expected_code: str
) -> None:
    source = _source(tmp_path, kind, _one_page_pdf(kind))
    output = tmp_path / "refused.png"

    with pytest.raises(PdfSandboxFailure) as failure:
        sandbox.admit_and_raster(source, output)

    assert failure.value.code == expected_code
    assert not output.exists()


def _source(directory: Path, name: str, payload: bytes) -> Path:
    source = directory / f"{name}.pdf"
    source.write_bytes(payload)
    # Docker bind-mounts this file directly. Under a root host, the scanner runs
    # as UID 65532 and must be able to read the harmless test fixture.
    source.chmod(0o644)
    return source


def _one_page_pdf(kind: str) -> bytes:
    catalog_extra = b""
    page_extra = b""
    extra_objects: list[bytes] = []
    content = b"BT /F1 8 Tf 5 40 Td (Visible text) Tj ET\n"
    if kind == "hidden":
        content += b"BT /F1 8 Tf 3 Tr 5 20 Td (Invisible OCR text) Tj ET\n"
    elif kind == "uri":
        page_extra = b" /Annots [6 0 R]"
        extra_objects = [
            b"<< /Type /Annot /Subtype /Link /Rect [5 35 60 48] /Border [0 0 1] "
            b"/C [0 0 1] /A << /S /URI /URI (https://example.invalid/) >> >>"
        ]
    elif kind == "javascript":
        catalog_extra = b" /OpenAction 6 0 R"
        extra_objects = [b"<< /Type /Action /S /JavaScript /JS (void 0;) >>"]
    elif kind == "embedded":
        catalog_extra = b" /Names << /EmbeddedFiles << /Names [(fixture.txt) 6 0 R] >> >>"
        extra_objects = [
            b"<< /Type /Filespec /F (fixture.txt) /EF << /F 7 0 R >> >>",
            b"<< /Type /EmbeddedFile /Length 8 >>\nstream\nharmless\nendstream",
        ]
    elif kind in {"c2pa", "c2pa_capital_filespec", "c2pa_mixed_attachment"}:
        filespec_type = b"/FileSpec" if kind == "c2pa_capital_filespec" else b"/Filespec"
        names = b"(manifest.c2pa) 6 0 R"
        associated = b"6 0 R"
        if kind == "c2pa_mixed_attachment":
            names += b" (ordinary.txt) 8 0 R"
            associated += b" 8 0 R"
        catalog_extra = (
            b" /AF [" + associated + b"] /Names << /EmbeddedFiles << /Names [" + names + b"] >> >>"
        )
        extra_objects = [
            b"<< /Type " + filespec_type + b" /F (manifest.c2pa) "
            b"/AFRelationship /C2PA_Manifest /EF << /F 7 0 R >> >>",
            b"<< /Type /EmbeddedFile /Subtype /application#2Fc2pa /Length 8 >>\n"
            b"stream\nharmless\nendstream",
        ]
        if kind == "c2pa_mixed_attachment":
            extra_objects.extend(
                [
                    b"<< /Type /Filespec /F (ordinary.txt) /EF << /F 9 0 R >> >>",
                    b"<< /Type /EmbeddedFile /Length 8 >>\nstream\nharmless\nendstream",
                ]
            )
    elif kind != "visible":
        raise ValueError(f"unknown PDF fixture kind: {kind}")
    return _pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R" + catalog_extra + b" >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >>" + page_extra + b" >>",
            f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"endstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            *extra_objects,
        ]
    )


def _blank_pdf(page_count: int) -> bytes:
    return _geometry_pdf([(72, 72, 0)] * page_count)


def _geometry_pdf(
    pages: list[tuple[int, int, int]], *, crop_box: tuple[int, int, int, int] | None = None
) -> bytes:
    page_count = len(pages)
    crop = "" if crop_box is None else f" /CropBox [{' '.join(str(value) for value in crop_box)}]"
    kids = " ".join(f"{number} 0 R" for number in range(4, page_count + 4))
    return _pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode(),
            b"<< /Length 0 >>\nstream\n\nendstream",
            *[
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                    f"/Rotate {rotation}{crop} /Contents 3 0 R >>"
                ).encode()
                for width, height, rotation in pages
            ],
        ]
    )


def _pdf(objects: list[bytes]) -> bytes:
    payload = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(payload)
