import configparser
import json
import os
import pty
import select
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "hf_test_credential_for_launcher_tests_only"


def run_launcher(tmp_path, action="configure", *, root=ROOT, **extra):
    env = {
        **os.environ,
        "UNFLATTEN_APP_DATA_DIR": str(tmp_path / "data with spaces"),
        "UNFLATTEN_APP_NONINTERACTIVE": "1",
        "HF_TOKEN": TOKEN,
        "HF_TOKEN_PATH": str(tmp_path / "missing-hf-token"),
        "UNFLATTEN_APP_LANG": "sk",
        **extra,
    }
    return subprocess.run(
        ["bash", str(root / "Spustit.sh"), action],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )


def test_configure_secret_is_private_and_never_echoed(tmp_path):
    result = run_launcher(tmp_path)
    assert result.returncode == 0, result.stderr
    secret = tmp_path / "data with spaces.launcher/secrets/hf-token"
    assert secret.read_text().strip() == TOKEN
    assert secret.stat().st_mode & 0o777 == 0o600
    config_text = (tmp_path / "data with spaces.launcher/app.env").read_text()
    assert TOKEN not in result.stdout + result.stderr + config_text


def test_configure_reuses_credentials_and_preserves_user_data(tmp_path):
    assert run_launcher(tmp_path).returncode == 0
    data = tmp_path / "data with spaces"
    (data / "jobs.sqlite3").write_bytes(b"preserved-database")
    (data / "principals.json").write_bytes(b"preserved-account")
    result = run_launcher(tmp_path, HF_TOKEN="", HF_TOKEN_PATH=str(tmp_path / "absent"))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "data with spaces.launcher/secrets/hf-token").read_text().strip() == TOKEN
    assert (data / "jobs.sqlite3").read_bytes() == b"preserved-database"
    assert (data / "principals.json").read_bytes() == b"preserved-account"


def test_start_without_explicit_docker_consent_refuses_before_starting(tmp_path):
    result = run_launcher(tmp_path, "start", UNFLATTEN_ACCEPT_ROOTFUL_SOCKET="0")
    assert result.returncode != 0
    assert "Docker" in result.stderr and "UNFLATTEN_ACCEPT_ROOTFUL_SOCKET=1" in result.stderr
    assert not (tmp_path / "data with spaces.launcher/docker-consent").exists()


@pytest.mark.parametrize("token", [TOKEN, ""])
def test_configure_composed_stack_is_isolated_cuda_auto_and_worker_only_secret(tmp_path, token):
    result = run_launcher(tmp_path, HF_TOKEN=token)
    assert result.returncode == 0, result.stderr
    rendered = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            str(tmp_path / "data with spaces.launcher/app.env"),
            "-f",
            str(ROOT / "deploy/distribution/compose.yaml"),
            "config",
            "--format",
            "json",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    config = json.loads(rendered.stdout)
    assert config["name"] == "unflatten-w-app-1-0"
    services = config["services"]
    principal_path = tmp_path / "first-start-principals.json"
    initialized = subprocess.run(
        ["bash", str(ROOT / "deploy/docker/entrypoint-init.sh")],
        env={
            **os.environ,
            **services["init"]["environment"],
            "UNFLATTEN_PRINCIPAL_FILE": str(principal_path),
        },
        text=True,
        capture_output=True,
        check=True,
    )
    credential = json.loads(principal_path.read_text())["principals"][0]["token"]
    assert credential not in initialized.stdout + initialized.stderr
    assert services["api"]["environment"]["UNFLATTEN_WEB_UI"] == "spa"
    assert services["api"]["environment"]["UNFLATTEN_BOOTSTRAP_MODEL_MANIFEST"] == (
        "/bootstrap/manifest.json"
    )
    worker = services["worker"]
    for key, value in {
        "UNFLATTEN_MODEL_VARIANT": "auto",
        "UNFLATTEN_DEVICE": "cuda:0",
        "UNFLATTEN_DEEPSTACK": "1",
        # empty: the worker's own defaults
        "UNFLATTEN_LOOP_GUARD": "",
        "UNFLATTEN_KV_CACHE_MODE": "",
    }.items():
        assert worker["environment"][key] == value
    assert worker["deploy"]["resources"]["reservations"]["devices"][0]["capabilities"] == ["gpu"]
    assert worker["environment"]["HF_TOKEN_PATH"] == "/run/secrets/hf_token"
    assert worker["secrets"][0]["source"] == "hf_token"
    for name in ("api", "init"):
        assert not services[name].get("secrets")
        assert "HF_TOKEN_PATH" not in services[name]["environment"]
        secret_path = Path(config["secrets"]["hf_token"]["file"])
        for volume in services[name]["volumes"]:
            if volume["type"] == "bind":
                assert not secret_path.is_relative_to(Path(volume["source"]))
    for service in services.values():
        assert service["image"].startswith("unflatten-w-app-")


@pytest.mark.parametrize("noninteractive", ["0", "1"])
def test_configure_without_hf_credentials_uses_a_private_empty_secret(tmp_path, noninteractive):
    result = run_launcher(tmp_path, HF_TOKEN="", UNFLATTEN_APP_NONINTERACTIVE=noninteractive)
    assert result.returncode == 0, result.stderr
    secret = tmp_path / "data with spaces.launcher/secrets/hf-token"
    assert secret.read_bytes() == b""
    assert secret.stat().st_mode & 0o777 == 0o600
    assert "token" not in result.stdout.lower() + result.stderr.lower()
    assert (tmp_path / "data with spaces.launcher/app.env").is_file()


def test_configure_uses_optional_cached_hf_credentials_without_echoing_them(tmp_path):
    cached = tmp_path / "cached-hf-token"
    cached.write_text(TOKEN)
    result = run_launcher(tmp_path, HF_TOKEN="", HF_TOKEN_PATH=str(cached))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "data with spaces.launcher/secrets/hf-token").read_text() == TOKEN
    assert TOKEN not in result.stdout + result.stderr


@pytest.mark.parametrize("token", ["invalid-credential", "hf_bad\nsecond-line", "hf_bad\rline"])
def test_configure_rejects_invalid_explicit_credentials_without_echoing_them(tmp_path, token):
    result = run_launcher(tmp_path, HF_TOKEN=token)
    assert result.returncode != 0
    assert token not in result.stdout + result.stderr
    assert not (tmp_path / "data with spaces.launcher/secrets/hf-token").exists()


def test_desktop_shortcut_launches_the_shipped_app_and_uses_its_icon(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "Instalovat-spustac.sh")],
        env={**os.environ, "XDG_DATA_HOME": str(tmp_path / "local share")},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    desktop = tmp_path / "local share/applications/unflatten-w.desktop"
    entry = configparser.ConfigParser(interpolation=None)
    entry.read(desktop)
    assert shlex.split(entry["Desktop Entry"]["Exec"]) == [
        "env", "UNFLATTEN_APP_FROM_SHORTCUT=1", str(ROOT / "Spustit.sh"),
    ]
    assert Path(entry["Desktop Entry"]["Icon"]).is_file()
    assert entry["Desktop Entry"]["Name"] == "Unflatten W 1.1"


def test_stop_pins_its_project_even_with_conflicting_inherited_project_name(tmp_path):
    assert run_launcher(tmp_path).returncode == 0
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$DOCKER_TEST_ARGS"\n')
    docker.chmod(0o755)
    args_path = tmp_path / "docker-args"
    result = run_launcher(
        tmp_path,
        "stop",
        PATH=str(bindir) + os.pathsep + os.environ["PATH"],
        COMPOSE_PROJECT_NAME="unrelated-production",
        DOCKER_TEST_ARGS=str(args_path),
    )
    assert result.returncode == 0, result.stderr
    args = args_path.read_text().splitlines()
    assert args[args.index("-p") + 1] == "unflatten-w-app-1-0"
    assert args[-1] == "down"


def test_start_pins_the_locally_built_sandbox_image_by_immutable_id(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(
        '#!/bin/sh\nif [ "$1" = image ] && [ "$2" = inspect ]; then\n'
        ' printf "sha256:%s\\n" '
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nfi\n"
        'case "$*" in\n  *"ps -a -q worker"*) echo worker-id ;;\n'
        "  'inspect '*) echo '0 running 2000-01-01T00:00:00Z' ;;\nesac\n"
    )
    docker.chmod(0o755)
    gpu = bindir / "nvidia-smi"
    gpu.write_text("#!/bin/sh\nexit 0\n")
    gpu.chmod(0o755)
    result = run_launcher(
        tmp_path,
        "start",
        PATH=str(bindir) + os.pathsep + os.environ["PATH"],
        UNFLATTEN_ACCEPT_ROOTFUL_SOCKET="1",
        UNFLATTEN_APP_OPEN_BROWSER="0",
    )
    assert result.returncode == 0, result.stderr
    config = (tmp_path / "data with spaces.launcher/app.env").read_text()
    assert "UNFLATTEN_APP_SANDBOX_IMAGE=sha256:" + "a" * 64 in config


def _runtime_stubs(tmp_path):
    bindir = tmp_path / "runtime-bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text("""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ['DOCKER_CALLS'], 'a') as log:
    log.write(json.dumps(args) + '\\n')
if 'build' in args and os.environ.get('DOCKER_BUILD_TOUCH'):
    with open(os.environ['DOCKER_BUILD_TOUCH'], 'a') as source:
        source.write('# changed while building\\n')
if 'up' in args:
    with open(os.environ['DOCKER_CALLS'] + '.catalog', 'a') as log:
        log.write(os.environ.get('UNFLATTEN_APP_MODELS_CONFIG', '') + '\\n')
    if os.environ.get('DOCKER_FAIL_UP'):
        sys.exit(1)
if args[:2] == ['image', 'inspect']:
    print('sha256:' + 'a' * 64)
if 'ps' in args and '--services' in args:
    print(os.environ.get('DOCKER_RUNNING', ''))
if 'ps' in args and '-q' in args:
    print('worker-id')
if args[0] == 'inspect':
    print('0 running 2000-01-01T00:00:00Z')
""")
    docker.chmod(0o755)
    gpu = bindir / "nvidia-smi"
    gpu.write_text("#!/bin/sh\nexit 0\n")
    gpu.chmod(0o755)
    return {
        "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
        "DOCKER_CALLS": str(tmp_path / "docker-calls.jsonl"),
        "UNFLATTEN_ACCEPT_ROOTFUL_SOCKET": "1",
        "UNFLATTEN_APP_OPEN_BROWSER": "0",
    }


def _docker_calls(env):
    return [json.loads(line) for line in Path(env["DOCKER_CALLS"]).read_text().splitlines()]


@pytest.mark.parametrize("action", ["start", "restart"])
def test_public_model_starts_and_restarts_without_hf_credentials(tmp_path, action):
    env = _runtime_stubs(tmp_path)
    secret = tmp_path / "data with spaces.launcher/secrets/hf-token"
    if action == "restart":
        assert run_launcher(tmp_path, UNFLATTEN_APP_PORT="18421").returncode == 0
        secret.write_bytes(b"")
    result = run_launcher(tmp_path, action, HF_TOKEN="", **env)
    assert result.returncode == 0, result.stderr
    assert secret.read_bytes() == b""
    assert secret.stat().st_mode & 0o777 == 0o600
    assert "token" not in result.stdout.lower() + result.stderr.lower()
    assert TOKEN not in result.stdout + result.stderr
    calls = _docker_calls(env)
    assert any("build" in call for call in calls)
    assert any("up" in call and "--force-recreate" in call for call in calls)
    if action == "restart":
        assert "18421" in result.stdout


def test_second_start_only_reopens_and_preserves_saved_environment(tmp_path):
    env = _runtime_stubs(tmp_path)
    first = run_launcher(tmp_path, "start", UNFLATTEN_APP_PORT="18421", **env)
    assert first.returncode == 0, first.stderr
    settings = tmp_path / "data with spaces.launcher/app.env"
    before = settings.read_bytes()
    Path(env["DOCKER_CALLS"]).write_text("")
    result = run_launcher(tmp_path, "start", DOCKER_RUNNING="api\nworker", **env)
    assert result.returncode == 0, result.stderr
    assert settings.read_bytes() == before
    assert "18421" in result.stdout
    assert not any(
        "build" in call or "up" in call or "--force-recreate" in call for call in _docker_calls(env)
    )


def test_start_with_live_worker_restores_api_without_recreating_worker(tmp_path):
    env = _runtime_stubs(tmp_path)
    assert run_launcher(tmp_path, "start", **env).returncode == 0
    Path(env["DOCKER_CALLS"]).write_text("")
    result = run_launcher(tmp_path, "start", DOCKER_RUNNING="worker", **env)
    assert result.returncode == 0, result.stderr
    calls = _docker_calls(env)
    assert not any("build" in call or "--force-recreate" in call for call in calls)
    up = next(call for call in calls if "up" in call)
    assert "--no-recreate" in up and "--no-build" in up


def test_explicit_restart_rebuilds_and_keeps_saved_port(tmp_path):
    env = _runtime_stubs(tmp_path)
    assert run_launcher(tmp_path, "start", UNFLATTEN_APP_PORT="18421", **env).returncode == 0
    Path(env["DOCKER_CALLS"]).write_text("")
    result = run_launcher(tmp_path, "restart", **env)
    assert result.returncode == 0, result.stderr
    assert (
        "UNFLATTEN_APP_PORT=18421" in (tmp_path / "data with spaces.launcher/app.env").read_text()
    )
    calls = _docker_calls(env)
    assert any("build" in call for call in calls)
    assert any("up" in call and "--force-recreate" in call for call in calls)


def test_reset_password_uses_saved_project_and_data_without_restart(tmp_path):
    env = _runtime_stubs(tmp_path)
    assert run_launcher(tmp_path, **env).returncode == 0
    result = run_launcher(tmp_path, "reset-password", COMPOSE_PROJECT_NAME="unrelated", **env)
    assert result.returncode == 0, result.stderr
    call = _docker_calls(env)[-1]
    assert call[call.index("-p") + 1] == "unflatten-w-app-1-0"
    assert call[-5:] == [
        "-m",
        "unflatten.service.web_auth_cli",
        "reset-password",
        "--data-dir",
        str(tmp_path / "data with spaces"),
    ]
    assert "--no-deps" in call and "--rm" in call
    assert not any("up" in c or "build" in c for c in _docker_calls(env))
    assert TOKEN not in result.stdout + result.stderr + repr(call)


@pytest.mark.parametrize("char", ["\\", ":", "%", ",", '"', "$", "\n", "\r", "\t"])
def test_unsupported_data_paths_fail_before_creating_any_files(tmp_path, char):
    target = tmp_path / ("unsupported" + char + "path")
    result = run_launcher(tmp_path, UNFLATTEN_APP_DATA_DIR=str(target))
    assert result.returncode != 0
    assert "nepodporované" in result.stderr
    assert not target.exists()
    assert not Path(str(target) + ".launcher").exists()


@pytest.mark.parametrize("script", ["Spustit.sh", "Instalovat-spustac.sh"])
def test_unsupported_source_path_fails_before_writing(tmp_path, script):
    import shutil

    source = tmp_path / "unflatten%f"
    source.mkdir()
    shutil.copy2(ROOT / script, source / script)
    (source / "deploy/distribution").mkdir(parents=True)
    shutil.copy2(
        ROOT / "deploy/distribution/messages.sh", source / "deploy/distribution/messages.sh"
    )
    if script == "Spustit.sh":
        shutil.copy2(
            ROOT / "deploy/distribution/launch.sh", source / "deploy/distribution/launch.sh"
        )
    data = tmp_path / "data"
    result = subprocess.run(
        ["bash", str(source / script), "configure"],
        env={
            **os.environ,
            "UNFLATTEN_APP_DATA_DIR": str(data),
            "XDG_DATA_HOME": str(tmp_path / "local"),
            "HF_TOKEN": TOKEN,
            "UNFLATTEN_APP_LANG": "sk",
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "nepodporované" in result.stderr
    assert not data.exists()
    assert not (tmp_path / "local/applications/unflatten-w.desktop").exists()


@pytest.mark.parametrize(("language", "expected"), [("en", "Local data:"), ("sk", "Lokálne dáta:")])
def test_launcher_can_be_used_in_both_languages_without_echoing_credentials(
    tmp_path, language, expected
):
    result = run_launcher(tmp_path, UNFLATTEN_APP_LANG=language)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
    assert TOKEN not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("locale", "expected"), [("en_US.UTF-8", "Invalid port."), ("sk_SK.UTF-8", "Neplatný port.")]
)
def test_launcher_uses_os_locale_when_no_language_override(tmp_path, locale, expected):
    result = run_launcher(
        tmp_path, UNFLATTEN_APP_LANG="", LC_ALL=locale, UNFLATTEN_APP_PORT="invalid"
    )
    assert result.returncode != 0
    assert expected in result.stderr


def test_english_alias_uses_same_configuration_and_data(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "Start.sh"), "configure"],
        env={
            **os.environ,
            "UNFLATTEN_APP_LANG": "en",
            "UNFLATTEN_APP_DATA_DIR": str(tmp_path / "shared data"),
            "UNFLATTEN_APP_NONINTERACTIVE": "1",
            "HF_TOKEN": TOKEN,
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Local data:" in result.stdout
    assert (tmp_path / "shared data.launcher/secrets/hf-token").read_text().strip() == TOKEN


def test_desktop_shortcut_has_english_default_and_slovak_description(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "Instalovat-spustac.sh")],
        env={
            **os.environ,
            "XDG_DATA_HOME": str(tmp_path / "local share"),
            "UNFLATTEN_APP_LANG": "en",
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    entry = configparser.ConfigParser(interpolation=None)
    entry.read(tmp_path / "local share/applications/unflatten-w.desktop")
    assert "editable Word" in entry["Desktop Entry"]["Comment"]
    assert "Wordu" in entry["Desktop Entry"]["Comment[sk]"]
    assert "applications menu" in result.stdout


def _app_env(tmp_path):
    lines = (tmp_path / "data with spaces.launcher/app.env").read_text().splitlines()
    return {key: value.strip('"') for key, value in (line.split("=", 1) for line in lines)}


def _compose_config(env_file, **env):
    rendered = subprocess.run(
        ["docker", "compose", "--env-file", str(env_file), "-f",
         str(ROOT / "deploy/distribution/compose.yaml"), "config", "--format", "json"],
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **env},
        check=False,
    )
    assert rendered.returncode == 0, rendered.stderr
    return json.loads(rendered.stdout)


def _mounts(service):
    return {volume["target"]: volume["source"] for volume in service["volumes"]}


def test_compose_settings_file_of_release_1_0_still_renders(tmp_path):
    data = tmp_path / "data"
    token = tmp_path / "hf-token"
    token.write_text("")
    env_file = tmp_path / "app.env"
    env_file.write_text(
        f'UNFLATTEN_HOST_DATA_DIR="{data}"\nUNFLATTEN_APP_UID=1000\nUNFLATTEN_APP_GID=1000\n'
        f"UNFLATTEN_DOCKER_GID=999\nUNFLATTEN_APP_PORT=8421\n"
        f'UNFLATTEN_APP_HF_TOKEN_FILE="{token}"\nUNFLATTEN_APP_SOURCE_ROOT="{ROOT}"\n'
        f"UNFLATTEN_APP_SANDBOX_IMAGE=sha256:{'a' * 64}\n"
    )

    config = _compose_config(env_file)

    mounts = _mounts(config["services"]["worker"])
    assert mounts["/config/models.json"] == str(ROOT / "deploy/distribution/models.json")
    assert mounts["/models/moe"] == str(data / "models/moe")
    environment = config["services"]["worker"]["environment"]
    assert environment["UNFLATTEN_SPECULATOR"] == ""
    # 1.0 had these two in its compose file, not in its settings file: they do not come back
    assert environment["UNFLATTEN_KV_CACHE_MODE"] == ""
    assert environment["UNFLATTEN_LOOP_GUARD"] == ""


def test_configure_model_options_are_saved_and_kept(tmp_path):
    assert run_launcher(tmp_path, UNFLATTEN_SPECULATOR="ngram").returncode == 0
    assert run_launcher(tmp_path, UNFLATTEN_TABLE_REPAIR="off").returncode == 0

    settings = _app_env(tmp_path)
    assert settings["UNFLATTEN_SPECULATOR"] == "ngram"
    assert settings["UNFLATTEN_TABLE_REPAIR"] == "off"
    config = _compose_config(
        tmp_path / "data with spaces.launcher/app.env"
    )["services"]["worker"]["environment"]
    assert config["UNFLATTEN_SPECULATOR"] == "ngram"
    assert config["UNFLATTEN_STORY_RULES"] == ""


def test_configure_model_option_with_a_newline_is_refused(tmp_path):
    result = run_launcher(tmp_path, UNFLATTEN_SPECULATOR="ngram\nUNFLATTEN_APP_PORT=1")

    assert result.returncode != 0
    assert not (tmp_path / "data with spaces.launcher/app.env").exists()


def _waiting_stubs(tmp_path, *, restarts="0", started="2000-01-01T00:00:00Z", ready_after=1):
    env = _runtime_stubs(tmp_path)
    bindir = tmp_path / "runtime-bin"
    (bindir / "docker").write_text(f"""#!/usr/bin/env bash
case "$*" in
  *"exec -T api"*)
    echo . >>"{tmp_path}/asked"
    [ "$(wc -l <"{tmp_path}/asked")" -ge {ready_after} ] ;;
  *"ps -a -q worker"*) echo worker-id ;;
  "inspect "*)
    echo . >>"{tmp_path}/looked"
    n=$(wc -l <"{tmp_path}/looked")
    echo "$(( {restarts} )) running {started}" ;;
  "image inspect "*) printf 'sha256:%064d\\n' 0 ;;
  *"logs --tail"*) echo LAST-WORKER-LINE ;;
esac
""")
    (bindir / "sleep").write_text("#!/bin/sh\nexit 0\n")
    (bindir / "sleep").chmod(0o755)
    return {**env, "UNFLATTEN_APP_READY_TIMEOUT_SECONDS": "100"}


def test_start_waits_until_the_new_worker_is_ready(tmp_path):
    result = run_launcher(tmp_path, "start", **_waiting_stubs(tmp_path, ready_after=3))

    assert result.returncode == 0, result.stderr
    assert "Model je pripravený." in result.stdout
    assert len((tmp_path / "asked").read_text().splitlines()) == 3


def test_start_ready_answer_of_a_just_started_worker_not_taken(tmp_path):
    stubs = _waiting_stubs(tmp_path, started="$(date -u +%Y-%m-%dT%H:%M:%SZ)")

    result = run_launcher(tmp_path, "start", **stubs)

    assert result.returncode != 0
    assert "LAST-WORKER-LINE" in result.stderr


def test_start_restarting_worker_is_reported(tmp_path):
    stubs = _waiting_stubs(
        tmp_path, restarts="n - 1", started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    )

    result = run_launcher(tmp_path, "start", **stubs)

    assert result.returncode != 0
    assert "4" in result.stderr and "LAST-WORKER-LINE" in result.stderr


def _catalogs(env):
    return Path(env["DOCKER_CALLS"] + ".catalog").read_text().split()


def _started(tmp_path, **extra):
    """An installation that was started once, with an empty record of docker calls after it."""
    env = _runtime_stubs(tmp_path)
    first = run_launcher(tmp_path, "start", UNFLATTEN_APP_PORT="18421", **env, **extra)
    assert first.returncode == 0, first.stderr
    Path(env["DOCKER_CALLS"]).write_text("")
    Path(env["DOCKER_CALLS"] + ".catalog").write_text("")
    return env


def _as_release_1_0(tmp_path):
    """Take out of the saved settings what release 1.0 did not write."""
    settings = tmp_path / "data with spaces.launcher/app.env"
    lines = settings.read_text().splitlines(keepends=True)
    settings.write_text("".join(x for x in lines if "APP_BUILD_ID" not in x and "CATALOG" not in x))


def _changes(env):
    return [call for call in _docker_calls(env) if "build" in call or "up" in call]


@pytest.mark.parametrize(
    ("language", "expected"),
    [("sk", "Nechajte dobehnúť"), ("en", "Let a running conversion finish")],
)
@pytest.mark.parametrize("running", ["api\nworker", "worker", "api"])
def test_start_outdated_installation_running_only_says_to_restart(
    tmp_path, language, expected, running,
):
    env = _started(tmp_path)
    _as_release_1_0(tmp_path)

    result = run_launcher(
        tmp_path, "start", DOCKER_RUNNING=running, UNFLATTEN_APP_LANG=language, **env
    )

    assert result.returncode == 0, result.stderr
    assert expected in result.stderr and "./Start.sh restart" in result.stderr
    # 1.0 saved no model list, so nothing is known to have changed about it
    assert "zoznam modelov" not in result.stderr and "model list" not in result.stderr
    assert _changes(env) == []


def test_start_outdated_installation_stopped_builds_the_new_version(tmp_path):
    env = _started(tmp_path)
    _as_release_1_0(tmp_path)

    result = run_launcher(tmp_path, "start", **env)

    assert result.returncode == 0, result.stderr
    assert any("build" in call for call in _docker_calls(env))
    assert any("--force-recreate" in call for call in _docker_calls(env))


def _copy_of_the_application(target):
    shutil.copytree(ROOT / "deploy", target / "deploy")
    for name in ("Start.sh", "Spustit.sh", "pyproject.toml"):
        shutil.copy2(ROOT / name, target / name)
    return target


def test_start_changed_source_of_the_application_is_outdated(tmp_path):
    app = _copy_of_the_application(tmp_path / "app")
    env = _runtime_stubs(tmp_path)
    assert run_launcher(tmp_path, "start", root=app, **env).returncode == 0
    Path(env["DOCKER_CALLS"]).write_text("")
    (app / "pyproject.toml").write_text("# a newer version\n")

    result = run_launcher(tmp_path, "start", root=app, DOCKER_RUNNING="api\nworker", **env)

    assert "./Start.sh restart" in result.stderr
    assert _changes(env) == []


def test_start_moved_application_folder_mounts_the_catalogue_from_there(tmp_path):
    old = _copy_of_the_application(tmp_path / "old")
    env = _runtime_stubs(tmp_path)
    assert run_launcher(tmp_path, "start", root=old, **env).returncode == 0
    new = old.rename(tmp_path / "new")
    Path(env["DOCKER_CALLS"]).write_text("")
    Path(env["DOCKER_CALLS"] + ".catalog").write_text("")

    result = run_launcher(tmp_path, "start", root=new, **env)

    assert result.returncode == 0, result.stderr
    assert _catalogs(env) == [str(new / "deploy/distribution/models.json")]
    assert not any("build" in call for call in _docker_calls(env))
    up = next(call for call in _docker_calls(env) if "up" in call)
    assert "--no-recreate" not in up and "--no-build" in up
    assert "UNFLATTEN_APP_MODELS_CONFIG" not in (
        tmp_path / "data with spaces.launcher/app.env"
    ).read_text()


@pytest.mark.parametrize("action", ["start", "restart"])
def test_start_missing_catalogue_is_refused_before_docker(tmp_path, action):
    app = _copy_of_the_application(tmp_path / "app")
    (app / "deploy/distribution/models.json").unlink()
    env = _runtime_stubs(tmp_path)

    result = run_launcher(tmp_path, action, root=app, **env)

    assert result.returncode != 0
    assert str(app / "deploy/distribution/models.json") in result.stderr
    assert not (app / "deploy/distribution/models.json").exists()
    assert not Path(env["DOCKER_CALLS"]).exists() or _changes(env) == []


@pytest.mark.parametrize(
    ("package", "catalog"), [(False, "models.json"), (True, "models.moe.json")]
)
def test_start_moe_package_on_the_computer_decides_the_catalog(tmp_path, package, catalog):
    if package:
        (tmp_path / "data with spaces/models/moe").mkdir(parents=True)
        (tmp_path / "data with spaces/models/moe/manifest.json").write_text("{}")
    env = _runtime_stubs(tmp_path)

    assert run_launcher(tmp_path, "start", **env).returncode == 0

    assert _catalogs(env) == [str(ROOT / "deploy/distribution" / catalog)]


@pytest.mark.parametrize("running", ["", "api\nworker"])
def test_start_deleted_moe_package_is_no_longer_offered(tmp_path, running):
    package = tmp_path / "data with spaces/models/moe/manifest.json"
    package.parent.mkdir(parents=True)
    package.write_text("{}")
    env = _started(tmp_path)
    package.unlink()

    result = run_launcher(tmp_path, "start", DOCKER_RUNNING=running, **env)

    assert result.returncode == 0, result.stderr
    if running:
        assert "./Start.sh restart" in result.stderr and _changes(env) == []
    else:
        assert _catalogs(env) == [str(ROOT / "deploy/distribution/models.json")]


def test_start_new_port_after_a_failed_first_start_is_used(tmp_path):
    env = _runtime_stubs(tmp_path)
    failed = run_launcher(
        tmp_path, "start", UNFLATTEN_APP_PORT="18421", DOCKER_FAIL_UP="1", **env
    )
    assert failed.returncode != 0

    result = run_launcher(tmp_path, "start", UNFLATTEN_APP_PORT="18555", **env)

    assert result.returncode == 0, result.stderr
    assert "18555" in result.stdout
    assert _app_env(tmp_path)["UNFLATTEN_APP_PORT"] == "18555"


@pytest.mark.parametrize(
    ("name", "value"), [("UNFLATTEN_SPECULATOR", "ngram"), ("UNFLATTEN_APP_PORT", "18555")]
)
def test_start_new_setting_while_running_is_named_not_dropped(tmp_path, name, value):
    env = _started(tmp_path)

    result = run_launcher(
        tmp_path, "start", DOCKER_RUNNING="api\nworker", **env, **{name: value}
    )

    assert result.returncode == 0, result.stderr
    assert name in result.stderr and "./Start.sh restart" in result.stderr
    assert "18421" in result.stdout
    assert _changes(env) == []


def test_start_new_setting_while_stopped_is_saved_and_used(tmp_path):
    env = _started(tmp_path)

    result = run_launcher(tmp_path, "start", UNFLATTEN_SPECULATOR="ngram", **env)

    assert result.returncode == 0, result.stderr
    assert _app_env(tmp_path)["UNFLATTEN_SPECULATOR"] == "ngram"
    assert any("--force-recreate" in call for call in _docker_calls(env))


def test_start_unchanged_settings_given_again_change_nothing(tmp_path):
    env = _started(tmp_path, UNFLATTEN_SPECULATOR="ngram")

    result = run_launcher(
        tmp_path, "start", DOCKER_RUNNING="api\nworker",
        UNFLATTEN_SPECULATOR="ngram", UNFLATTEN_APP_PORT="18421", **env,
    )

    assert "restart" not in result.stderr
    assert _changes(env) == []


def test_configure_web_ui_none_serves_the_api_without_pages(tmp_path):
    assert run_launcher(tmp_path, UNFLATTEN_WEB_UI="none").returncode == 0

    config = _compose_config(tmp_path / "data with spaces.launcher/app.env")

    assert config["services"]["api"]["environment"]["UNFLATTEN_WEB_UI"] == "none"


def test_start_source_changed_during_the_build_is_noticed_next_time(tmp_path):
    app = _copy_of_the_application(tmp_path / "app")
    env = _runtime_stubs(tmp_path)
    first = run_launcher(
        tmp_path, "start", root=app, DOCKER_BUILD_TOUCH=str(app / "pyproject.toml"), **env
    )
    assert first.returncode == 0, first.stderr

    result = run_launcher(tmp_path, "start", root=app, DOCKER_RUNNING="api\nworker", **env)

    assert "./Start.sh restart" in result.stderr


def test_start_failed_up_says_how_to_give_another_port(tmp_path):
    env = _runtime_stubs(tmp_path)

    result = run_launcher(tmp_path, "start", DOCKER_FAIL_UP="1", **env)

    assert result.returncode != 0
    assert "UNFLATTEN_APP_PORT=" in result.stderr


@pytest.mark.parametrize("action", ["start", "restart"])
def test_start_new_port_with_only_the_worker_up_is_used(tmp_path, action):
    env = _runtime_stubs(tmp_path)
    assert run_launcher(
        tmp_path, "start", UNFLATTEN_APP_PORT="18421", DOCKER_FAIL_UP="1", **env
    ).returncode != 0
    Path(env["DOCKER_CALLS"]).write_text("")

    result = run_launcher(
        tmp_path, action, UNFLATTEN_APP_PORT="18555", DOCKER_RUNNING="worker", **env
    )

    assert result.returncode == 0, result.stderr
    assert "http://127.0.0.1:18555/" in result.stdout
    assert _app_env(tmp_path)["UNFLATTEN_APP_PORT"] == "18555"
    if action == "start":
        # the worker may be converting: only the API is created
        (up,) = _changes(env)
        assert up[-4:] == ["-d", "--no-build", "--no-deps", "api"]


def _on_a_terminal(tmp_path, command, **extra):
    """`command` as a terminal runs it, with no shell in between: (process id, the terminal's
    other end)."""
    env = {
        **os.environ,
        "UNFLATTEN_APP_DATA_DIR": str(tmp_path / "data with spaces"),
        "HF_TOKEN": TOKEN,
        "UNFLATTEN_APP_LANG": "en",
        **extra,
    }
    pid, terminal = pty.fork()
    if pid == 0:
        os.execvpe(command[0], command, env)
    return pid, terminal


def _read(terminal, until, seconds=8):
    seen = b""
    deadline = time.monotonic() + seconds
    while until not in seen and time.monotonic() < deadline:
        if not select.select([terminal], [], [], 0.2)[0]:
            continue
        try:
            chunk = os.read(terminal, 4096)
        except OSError:  # the program ended
            break
        if not chunk:
            break
        seen += chunk
    return seen


@pytest.mark.parametrize(
    ("direct", "shortcut", "waits"),
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["terminal-of-its-own", "shortcut", "from-a-shell"],
)
def test_start_restart_message_stays_in_a_terminal_that_would_close(
    tmp_path, direct, shortcut, waits,
):
    env = _started(tmp_path)
    _as_release_1_0(tmp_path)
    launcher = ["bash", str(ROOT / "Spustit.sh"), "start"]
    command = launcher if direct else ["bash", "-c", f"{shlex.join(launcher)}; exit $?"]
    extra = {"UNFLATTEN_APP_FROM_SHORTCUT": "1"} if shortcut else {}

    pid, terminal = _on_a_terminal(
        tmp_path, command, DOCKER_RUNNING="api\nworker", **env, **extra
    )
    try:
        seen = _read(terminal, b"Press Enter")
        assert b"./Start.sh restart" in seen
        assert (b"Press Enter" in seen) is waits
        if waits:
            assert os.waitpid(pid, os.WNOHANG) == (0, 0)
            os.write(terminal, b"\n")
        _read(terminal, b"never printed")
        assert os.waitpid(pid, 0)[1] == 0
    finally:
        os.close(terminal)


def test_start_from_the_shortcut_without_a_terminal_does_not_wait(tmp_path):
    env = _started(tmp_path)
    _as_release_1_0(tmp_path)

    result = run_launcher(
        tmp_path, "start", DOCKER_RUNNING="api\nworker", UNFLATTEN_APP_FROM_SHORTCUT="1", **env
    )

    assert result.returncode == 0, result.stderr
    assert "Press Enter" not in result.stderr and "Enter" not in result.stdout


# Every setting docs/USAGE.md gives, with the values it names; `default` removes the saved one.
_SETTINGS = {
    "UNFLATTEN_TABLE_READER": ("off",),
    "UNFLATTEN_TABLE_READER_DRAFT": ("off",),
    "UNFLATTEN_TABLE_REPAIR": ("off",),
    "UNFLATTEN_STORY_RULES": ("off",),
    "UNFLATTEN_LOOP_CUT": ("off",),
    "UNFLATTEN_SPECULATOR": ("off", "ngram"),
    "UNFLATTEN_KV_CACHE_MODE": ("bf16_dynamic",),
    "UNFLATTEN_LOOP_GUARD": ("bundle", "v2", "v3"),
    "UNFLATTEN_WEB_UI": ("spa", "none"),
}
_REFUSED = [
    *((name, "on") for name in _SETTINGS),
    ("UNFLATTEN_SPECULATOR", "ngram+dflash2"),
    ("UNFLATTEN_SPECULATOR", "off ngram"),
    ("UNFLATTEN_KV_CACHE_MODE", "static"),
    ("UNFLATTEN_LOOP_GUARD", "v1"),
    ("UNFLATTEN_WEB_UI", "legacy"),
]


def _settings_file(tmp_path):
    return tmp_path / "data with spaces.launcher/app.env"


@pytest.mark.parametrize(
    ("name", "value"), [(name, value) for name, values in _SETTINGS.items() for value in values]
)
def test_configure_saves_a_documented_value_and_default_removes_it(tmp_path, name, value):
    saved = run_launcher(tmp_path, **{name: value})
    assert saved.returncode == 0, saved.stderr
    assert _app_env(tmp_path)[name] == value
    assert run_launcher(tmp_path).returncode == 0
    assert _app_env(tmp_path)[name] == value

    removed = run_launcher(tmp_path, **{name: "default"})

    assert removed.returncode == 0, removed.stderr
    assert name not in _app_env(tmp_path)


@pytest.mark.parametrize(("name", "value"), _REFUSED)
def test_configure_refuses_another_value_before_anything_is_saved(tmp_path, name, value):
    assert run_launcher(tmp_path).returncode == 0
    before = _settings_file(tmp_path).read_bytes()

    result = run_launcher(tmp_path, **{name: value})

    assert result.returncode != 0
    assert f"{name}={value}" in result.stderr and f"{name}=default" in result.stderr
    assert _settings_file(tmp_path).read_bytes() == before


@pytest.mark.parametrize("action", ["start", "restart"])
@pytest.mark.parametrize("running", ["", "api\nworker", "worker"])
def test_start_refused_value_changes_no_file_and_no_container(tmp_path, action, running):
    env = _started(tmp_path)
    before = _settings_file(tmp_path).read_bytes()

    result = run_launcher(
        tmp_path, action, DOCKER_RUNNING=running, UNFLATTEN_SPECULATOR="on", **env
    )

    assert result.returncode != 0
    assert _changes(env) == []
    assert _settings_file(tmp_path).read_bytes() == before


@pytest.mark.parametrize(("name", "value"), _REFUSED)
@pytest.mark.parametrize("action", ["start", "restart", "configure"])
def test_start_bad_saved_value_is_named_and_nothing_is_started(tmp_path, name, value, action):
    env = _started(tmp_path)
    with _settings_file(tmp_path).open("a") as settings:
        settings.write(f"{name}={value}\n")
    before = _settings_file(tmp_path).read_bytes()

    result = run_launcher(tmp_path, action, **env)

    assert result.returncode != 0
    assert f"{name}={value}" in result.stderr and f"{name}=default" in result.stderr
    assert _changes(env) == []
    assert _settings_file(tmp_path).read_bytes() == before


@pytest.mark.parametrize("name", list(_SETTINGS))
def test_start_default_removes_a_bad_saved_value(tmp_path, name):
    env = _started(tmp_path)
    with _settings_file(tmp_path).open("a") as settings:
        settings.write(f"{name}=on\n")

    result = run_launcher(tmp_path, "restart", **env, **{name: "default"})

    assert result.returncode == 0, result.stderr
    assert name not in _app_env(tmp_path)
    assert any("--force-recreate" in call for call in _docker_calls(env))


def test_start_the_last_of_two_saved_lines_counts_as_it_does_for_compose(tmp_path):
    env = _started(tmp_path, UNFLATTEN_SPECULATOR="off")
    with _settings_file(tmp_path).open("a") as settings:
        settings.write("UNFLATTEN_SPECULATOR=on\n")

    result = run_launcher(tmp_path, "start", **env)

    assert result.returncode != 0
    assert "UNFLATTEN_SPECULATOR=on" in result.stderr


@pytest.mark.parametrize(
    ("language", "expected", "command"),
    [("sk", "Nič sa nezmenilo", "./Spustit.sh restart"),
     ("en", "Nothing was changed", "./Start.sh restart")],
)
def test_configure_refused_value_is_explained_in_both_languages(
    tmp_path, language, expected, command,
):
    result = run_launcher(tmp_path, UNFLATTEN_APP_LANG=language, UNFLATTEN_LOOP_CUT="on")

    assert expected in result.stderr
    assert f"UNFLATTEN_LOOP_CUT=default {command}" in result.stderr
    assert "off, default" in result.stderr
    assert not _settings_file(tmp_path).exists()


@pytest.mark.parametrize("action", ["status", "logs", "stop", "reset-password"])
def test_commands_that_start_nothing_work_with_a_bad_saved_value(tmp_path, action):
    env = _started(tmp_path)
    with _settings_file(tmp_path).open("a") as settings:
        settings.write("UNFLATTEN_SPECULATOR=on\n")

    result = run_launcher(tmp_path, action, **env)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("package", "speculator", "accepted"),
    [(False, "", True), (False, "off", True), (False, "ngram", False),
     (True, "", False), (True, "off", False)],
)
def test_configure_dynamic_cache_is_for_dense_without_the_speed_up(
    tmp_path, package, speculator, accepted,
):
    if package:
        (tmp_path / "data with spaces/models/moe").mkdir(parents=True)
        (tmp_path / "data with spaces/models/moe/manifest.json").write_text("{}")

    result = run_launcher(
        tmp_path, UNFLATTEN_KV_CACHE_MODE="bf16_dynamic", UNFLATTEN_SPECULATOR=speculator
    )

    assert (result.returncode == 0) is accepted, result.stderr
    if not accepted:
        assert "UNFLATTEN_KV_CACHE_MODE=default" in result.stderr
        assert not _settings_file(tmp_path).exists()


def test_start_moe_package_added_next_to_the_dynamic_cache_is_refused(tmp_path):
    env = _started(tmp_path, UNFLATTEN_KV_CACHE_MODE="bf16_dynamic")
    (tmp_path / "data with spaces/models/moe/manifest.json").write_text("{}")

    result = run_launcher(tmp_path, "restart", **env)

    assert result.returncode != 0
    assert "UNFLATTEN_KV_CACHE_MODE=default" in result.stderr
    assert _changes(env) == []


@pytest.mark.parametrize(("saved", "named"), [("off", True), ("", False)])
def test_start_default_given_while_running_is_named_only_if_it_removes(tmp_path, saved, named):
    env = _started(tmp_path, UNFLATTEN_LOOP_CUT=saved)

    result = run_launcher(
        tmp_path, "start", DOCKER_RUNNING="api\nworker", UNFLATTEN_LOOP_CUT="default", **env
    )

    assert result.returncode == 0, result.stderr
    assert ("UNFLATTEN_LOOP_CUT" in result.stderr) is named
    assert _changes(env) == []


def test_start_refusal_stays_in_a_terminal_that_would_close(tmp_path):
    env = _started(tmp_path)

    pid, terminal = _on_a_terminal(
        tmp_path, ["bash", str(ROOT / "Spustit.sh"), "start"],
        UNFLATTEN_SPECULATOR="on", **env,
    )
    try:
        assert b"Press Enter" in _read(terminal, b"Press Enter")
        assert os.waitpid(pid, os.WNOHANG) == (0, 0)
        os.write(terminal, b"\n")
        _read(terminal, b"never printed")
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) != 0
    finally:
        os.close(terminal)
