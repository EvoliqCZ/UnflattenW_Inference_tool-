from __future__ import annotations

import os
import shutil
import subprocess

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_service_oci_image_imports_diagnostic_api_without_renderer() -> None:
    image = os.environ.get("UNFLATTEN_SERVICE_OCI_IMAGE")
    if image is None:
        pytest.skip("UNFLATTEN_SERVICE_OCI_IMAGE is not set to a reviewed immutable image")
    if "@sha256:" not in image:
        pytest.skip("UNFLATTEN_SERVICE_OCI_IMAGE is not digest pinned")
    if shutil.which("podman") is None:
        pytest.skip("Podman is not installed")

    probe = subprocess.run(
        [
            "podman",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            image,
            "python",
            "-c",
            (
                "import sys; import unflatten.service.api; "
                "assert not any(n.startswith('unflatten.renderer') for n in sys.modules)"
            ),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
