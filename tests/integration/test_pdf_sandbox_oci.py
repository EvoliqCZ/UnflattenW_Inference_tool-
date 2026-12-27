from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from unflatten.service.pdf_sandbox import PdfSandbox
from unflatten.service.policy import load_runtime_policy

pytestmark = [pytest.mark.integration, pytest.mark.slow]

_RUNTIMES = ("docker", "podman")


def _selected_runtimes() -> tuple[str, ...]:
    """UNFLATTEN_SANDBOX_RUNTIME narrows which runtime this run exercises."""
    requested = os.environ.get("UNFLATTEN_SANDBOX_RUNTIME")
    if requested:
        return (requested,)
    return _RUNTIMES


def _is_rootless(runtime: str) -> bool | None:
    if runtime == "docker":
        result = subprocess.run(
            ["docker", "info", "--format", "{{json .SecurityOptions}}"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        return "name=rootless" in result.stdout
    result = subprocess.run(
        ["podman", "info", "--format", "{{.Host.Security.Rootless}}"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() == "true"


def _build_image(runtime: str, repository: Path) -> tuple[str, bool]:
    """Build the sandbox image under `runtime`; return (pinned image ref, allow_rootful)."""
    rootless = _is_rootless(runtime)
    if rootless is None:
        pytest.skip(f"{runtime} info is unavailable")
    if runtime == "podman":
        if not rootless:
            pytest.skip("rootful Podman is refused by design (D8) and never made ready")
        tag = "localhost/unflatten-pdf-sandbox:test"
        subprocess.run(
            [
                "podman",
                "build",
                "--pull=always",
                "-t",
                tag,
                "-f",
                str(repository / "deploy/pdf-sandbox/Containerfile"),
                str(repository / "deploy/pdf-sandbox"),
            ],
            check=True,
            timeout=300,
        )
        digest = subprocess.run(
            ["podman", "image", "inspect", "--format", "{{.Digest}}", tag],
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return f"{tag.split(':')[0]}@{digest}", False

    # docker: this host is observed rootful-only (no rootless docker, no podman), so a
    # locally built docker image is pinned by its local ID (D8) and readiness/build only
    # succeed with allow_rootful=True when the daemon is rootful.
    tag = "unflatten/pdf-sandbox:oci-test"
    subprocess.run(
        [
            "docker",
            "build",
            "-t",
            tag,
            "-f",
            str(repository / "deploy/pdf-sandbox/Containerfile"),
            str(repository / "deploy/pdf-sandbox"),
        ],
        check=True,
        timeout=300,
    )
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    return image_id, not rootless


@pytest.mark.parametrize("runtime", _RUNTIMES)
def test_digest_pinned_image_inspects_then_rasters_at_300_dpi(
    runtime: str, tmp_path: Path
) -> None:
    if runtime not in _selected_runtimes():
        pytest.skip(f"UNFLATTEN_SANDBOX_RUNTIME excludes {runtime}")
    if shutil.which(runtime) is None:
        pytest.skip(f"{runtime} is not installed")
    repository = Path(__file__).parents[2]
    image, allow_rootful = _build_image(runtime, repository)
    source = tmp_path / "source.pdf"
    source.write_bytes(_one_page_pdf())
    output = tmp_path / "page.png"
    sandbox = PdfSandbox(
        policy=load_runtime_policy(),
        image=image,
        runtime=runtime,
        allow_rootful=allow_rootful,
    )

    readiness = sandbox.readiness()
    assert readiness["ready"] is True, readiness
    report = sandbox.admit_and_raster(source, output)

    assert report.page_count == 1
    assert (report.raster_width_pixels, report.raster_height_pixels) == (2550, 3300)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def _one_page_pdf() -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
        b"<< /Length 0 >>\nstream\n\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode())
        payload.extend(obj)
        payload.extend(b"\nendobj\n")
    xref = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(payload)
