#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "${BASH_SOURCE[0]}")/messages.sh"
validate_path() {
    case "$1" in
        *$'\n'*|*$'\r'*|*$'\t'*|*'"'*|*'\'*|*'$'*|*'%'*|*':'*|*','*)
            printf 'Unflatten W: %s\n' "$(message unsupported_path)" >&2
            exit 1 ;;
    esac
}
validate_path "${BASH_SOURCE[0]}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
DATA_INPUT="${UNFLATTEN_APP_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/unflatten-w-app-1.0}"
validate_path "$DATA_INPUT"
DATA="$(realpath -m -- "$DATA_INPUT")"
validate_path "$ROOT"
validate_path "$DATA"
CONTROL="${DATA}.launcher"
UNFLATTEN_REQUESTED_PORT="${UNFLATTEN_APP_PORT:-}"
PORT="${UNFLATTEN_REQUESTED_PORT:-8421}"
COMPOSE="$ROOT/deploy/distribution/compose.yaml"
die() { printf 'Unflatten W: %s\n' "$*" >&2; exit 1; }
[[ "$PORT" =~ ^[0-9]+$ ]] && ((PORT > 1023 && PORT < 65536)) || die "$(message invalid_port)"
# Compose must use this launcher's saved paths, identities and port, even
# when unrelated deployment variables were inherited from the shell.
unset UNFLATTEN_HOST_DATA_DIR UNFLATTEN_APP_UID UNFLATTEN_APP_GID
unset UNFLATTEN_DOCKER_GID UNFLATTEN_APP_PORT UNFLATTEN_APP_HF_TOKEN_FILE
unset UNFLATTEN_APP_SOURCE_ROOT UNFLATTEN_APP_SANDBOX_IMAGE UNFLATTEN_APP_MODELS_CONFIG
# Settings of the model process and the pages (docs/USAGE.md). One given when the
# application is configured is saved; afterwards the saved value counts, and
# `default` removes it.
OPTIONS=(UNFLATTEN_TABLE_READER UNFLATTEN_TABLE_READER_DRAFT UNFLATTEN_TABLE_REPAIR
    UNFLATTEN_STORY_RULES UNFLATTEN_LOOP_CUT UNFLATTEN_SPECULATOR UNFLATTEN_KV_CACHE_MODE
    UNFLATTEN_LOOP_GUARD UNFLATTEN_WEB_UI)
declare -A requested=()
for key in "${OPTIONS[@]}"; do
    if [[ -n "${!key:-}" ]]; then requested[$key]="${!key}"; fi
    unset "$key"
done

read_saved_port() {
    local key value
    while IFS='=' read -r key value; do
        if [[ "$key" == UNFLATTEN_APP_PORT ]]; then
            [[ "$value" =~ ^[0-9]+$ ]] && ((value > 1023 && value < 65536)) || die "$(message invalid_saved_port)"
            PORT="$value"
            return
        fi
    done < "$CONTROL/app.env"
    die "$(message missing_port)"
}
[[ ! -f "$CONTROL/app.env" || -n "${UNFLATTEN_REQUESTED_PORT:-}" ]] || read_saved_port

# The value of $1 in the saved settings. They are read, never run. Of two lines
# the last counts, as it does for compose.
saved_value() {
    local key value found=''
    [[ -f "$CONTROL/app.env" ]] || return 0
    while IFS='=' read -r key value; do
        if [[ "$key" == "$1" ]]; then found="$value"; fi
    done < "$CONTROL/app.env"
    printf '%s' "$found"
}

# What option $1 will be: the given value, else the saved one. Empty: not set.
effective() {
    local value="${requested[$1]:-$(saved_value "$1")}"
    [[ "$value" == default ]] || printf '%s' "$value"
}

# The model list. A local model package is offered only when it is on this computer.
catalog_name() {
    if [[ -f "$DATA/models/moe/manifest.json" ]]; then printf models.moe.json; else printf models.json; fi
}

# Where the application folder is now is worked out on every start and never
# read back: the folder may have been moved or replaced since.
export UNFLATTEN_APP_SOURCE_ROOT="$ROOT"
export UNFLATTEN_APP_MODELS_CONFIG="$ROOT/deploy/distribution/$(catalog_name)"

# Docker would make a directory where a file to mount is missing.
require_catalog() {
    [[ -f "$UNFLATTEN_APP_MODELS_CONFIG" ]] || die "$(message missing_catalog) $UNFLATTEN_APP_MODELS_CONFIG"
}

# What goes into the images, by content and relative path: the same after the folder moved.
build_id() {
    (
        cd "$ROOT"
        inputs=()
        for input in .dockerignore pyproject.toml uv.lock src scripts vendor web \
            deploy/distribution deploy/docker deploy/pdf-sandbox; do
            [[ ! -e "$input" ]] || inputs+=("$input")
        done
        find "${inputs[@]}" \
            \( -name node_modules -o -name dist -o -name coverage -o -name playwright-report \
                -o -name test-results -o -name __pycache__ -o -name '*.egg-info' \) -prune \
            -o -type f ! -name '*.pyc' ! -name '*.md' -print0 |
            LC_ALL=C sort -z | xargs -0r sha256sum
    ) | sha256sum | cut -c1-64
}

# In what the running application differs from this folder and this call.
differences() {
    local key catalog
    catalog="$(saved_value UNFLATTEN_APP_CATALOG)"
    [[ "$(saved_value UNFLATTEN_APP_BUILD_ID)" == "$(build_id)" ]] || printf '%s\n' "$(message changed_version)"
    [[ -z "$catalog" || "$catalog" == "$(catalog_name)" ]] || printf '%s\n' "$(message changed_models)"
    [[ -z "$UNFLATTEN_REQUESTED_PORT" || "$(saved_value UNFLATTEN_APP_PORT)" == "$PORT" ]] || printf 'UNFLATTEN_APP_PORT\n'
    for key in "${OPTIONS[@]}"; do
        [[ -z "${requested[$key]:-}" || "$(saved_value "$key")" == "$(effective "$key")" ]] || printf '%s\n' "$key"
    done
}

configure() {
    local key value options=''
    for key in "${OPTIONS[@]}"; do
        value="$(effective "$key")"
        [[ -z "$value" ]] || options+="$key=$value"$'\n'
    done
    mkdir -p "$CONTROL/secrets" "$DATA/artifacts" "$DATA/work" "$DATA/hf-cache" "$DATA/home" \
        "$DATA/models/moe"
    chmod 700 "$DATA" "$CONTROL" "$CONTROL/secrets"
    local token="${HF_TOKEN:-}" cached
    if [[ -z "$token" && ! -s "$CONTROL/secrets/hf-token" ]]; then
        cached="${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}"
        if [[ -s "$cached" ]]; then token="$(cat -- "$cached")"; fi
    fi
    if [[ -n "$token" ]]; then
        [[ "$token" != *$'\n'* && "$token" != *$'\r'* && "$token" == hf_* ]] || die "$(message invalid_hf_token)"
        printf '%s' "$token" > "$CONTROL/secrets/hf-token"
    elif [[ ! -e "$CONTROL/secrets/hf-token" ]]; then
        # Public models download anonymously when Hugging Face reads an empty
        # token file. Keep the same worker-only secret mount in both modes.
        : > "$CONTROL/secrets/hf-token"
    fi
    chmod 600 "$CONTROL/secrets/hf-token"
    unset token
    local docker_gid
    docker_gid="$(stat -c %g /var/run/docker.sock 2>/dev/null || printf '0')"
    cat > "$CONTROL/app.env" <<EOF
UNFLATTEN_HOST_DATA_DIR="$DATA"
UNFLATTEN_APP_UID=$(id -u)
UNFLATTEN_APP_GID=$(id -g)
UNFLATTEN_DOCKER_GID=$docker_gid
UNFLATTEN_APP_PORT=$PORT
UNFLATTEN_APP_HF_TOKEN_FILE="$CONTROL/secrets/hf-token"
UNFLATTEN_APP_SOURCE_ROOT="$ROOT"
EOF
    printf '%s' "$options" >> "$CONTROL/app.env"
    chmod 600 "$CONTROL/app.env"
    printf 'Unflatten W 1.1 · EVOLIQ s.r.o.\n%s%s\n' "$(message local_data)" "$DATA"
}

compose() { docker compose -p unflatten-w-app-1-0 --env-file "$CONTROL/app.env" -f "$COMPOSE" "$@"; }

consent() {
    [[ -f "$CONTROL/docker-consent" ]] && return
    if [[ "${UNFLATTEN_ACCEPT_ROOTFUL_SOCKET:-0}" != 1 ]]; then
        if [[ "${UNFLATTEN_APP_NONINTERACTIVE:-0}" == 1 || ! -t 0 ]]; then
            die "$(message docker_consent_required)"
        fi
        printf '%s' "$(message docker_consent_prompt)" >&2
        local choice
        read -r choice
        [[ "$choice" == ano || "$choice" == áno || "$choice" == yes ]] || die "$(message docker_consent_denied)"
    fi
    mkdir -p "$CONTROL"
    chmod 700 "$CONTROL"
    printf 'docker-sandbox-access-accepted-v1\n' > "$CONTROL/docker-consent"
    chmod 600 "$CONTROL/docker-consent"
}

# `up` returns once the containers are created. The API keeps the last word of a
# worker for some seconds after that worker is gone, so "ready" counts only when
# the worker now running has been up for longer than that.
_STALE_SECONDS=30
_MAX_RESTARTS=3
_API_IS_READY='import urllib.request
urllib.request.urlopen("http://127.0.0.1:8000/health/ready", timeout=5)'

# restart count, status and start time of the worker container
worker_state() {
    local id
    id="$(compose ps -a -q worker)"
    [[ -z "$id" ]] || docker inspect --format '{{.RestartCount}} {{.State.Status}} {{.State.StartedAt}}' "$id"
}

up_for_long_enough() {
    local since
    since="$(date -d "$1" +%s 2>/dev/null)" || return 1
    (($(date +%s) - since > _STALE_SECONDS))
}

give_up() {
    printf 'Unflatten W: %s\n' "$1" >&2
    compose logs --tail 40 worker >&2
    die "$(message not_ready)"
}

wait_until_ready() {
    local limit="${UNFLATTEN_APP_READY_TIMEOUT_SECONDS:-3600}" waited=0 before='' restarted=0
    local count state started
    printf '%s\n' "$(message waiting)"
    while :; do
        count='' state='' started=''
        read -r count state started <<<"$(worker_state)" || true
        before="${before:-$count}"
        restarted=$((${count:-0} - ${before:-0}))
        ((restarted <= _MAX_RESTARTS)) || give_up "$(message worker_restarts) $restarted"
        case "$state" in
            exited|dead) give_up "$(message worker_stopped)" ;;
        esac
        if [[ "$state" == running ]] && up_for_long_enough "$started" \
            && compose exec -T api python3 -c "$_API_IS_READY" >/dev/null 2>&1; then
            break
        fi
        ((waited < limit)) || give_up "$(message wait_limit) $limit s"
        sleep 10
        waited=$((waited + 10))
    done
    printf '%s\n' "$(message ready)"
}

open_app() {
    printf '\nUnflatten W 1.1: http://127.0.0.1:%s/\n%s\n' "$PORT" "$(message gpu_prepare)"
    if [[ "${UNFLATTEN_APP_OPEN_BROWSER:-1}" == 1 ]] && command -v xdg-open >/dev/null; then
        xdg-open "http://127.0.0.1:$PORT/" >/dev/null 2>&1 || true
    fi
}

# A terminal opened just for this program closes with it, and the message with it.
# Waits only for a person: both ends must be a terminal.
keep_message_in_view() {
    [[ -t 0 && -t 1 && "${UNFLATTEN_APP_NONINTERACTIVE:-0}" != 1 ]] || return 0
    # from the desktop shortcut, or started by the terminal itself and not by a shell
    [[ "${UNFLATTEN_APP_FROM_SHORTCUT:-0}" == 1 || "$(ps -o sid= -p $$ | tr -d ' ')" == "$$" ]] || return 0
    local key
    read -rp "$(message press_enter) " key || true
}

# The values option $1 takes, besides `default`.
allowed_values() {
    case "$1" in
        UNFLATTEN_SPECULATOR) printf 'off ngram' ;;
        UNFLATTEN_KV_CACHE_MODE) printf 'bf16_dynamic' ;;
        UNFLATTEN_LOOP_GUARD) printf 'bundle v2 v3' ;;
        UNFLATTEN_WEB_UI) printf 'spa none' ;;
        *) printf 'off' ;;
    esac
}

# Stop: option $1 cannot be what it is. $2 says why.
refuse_option() {
    printf 'Unflatten W: %s %s %s=default %s\n' \
        "$2" "$(message remove_option)" "$1" "$(message restart_command)" >&2
    keep_message_in_view
    exit 1
}

# Before anything is saved, built or recreated: a value the model process refuses
# would make it restart for ever.
check_options() {
    local key value allowed
    for key in "${OPTIONS[@]}"; do
        value="$(effective "$key")"
        [[ -n "$value" ]] || continue
        for allowed in $(allowed_values "$key"); do
            [[ "$value" != "$allowed" ]] || continue 2
        done
        allowed="$(allowed_values "$key")"
        refuse_option "$key" "$(message invalid_option) $key=$value. $(message allowed) ${allowed// /, }, default."
    done
    # The n-gram speed-up, which a MoE package turns on, needs the default cache.
    if [[ "$(effective UNFLATTEN_KV_CACHE_MODE)" == bf16_dynamic ]] &&
        [[ "$(effective UNFLATTEN_SPECULATOR)" == ngram || "$(catalog_name)" != models.json ]]; then
        refuse_option UNFLATTEN_KV_CACHE_MODE "$(message dense_only_cache)"
    fi
}

# Give the API another port without touching the worker.
move_api() {
    sed -i "s/^UNFLATTEN_APP_PORT=.*/UNFLATTEN_APP_PORT=$PORT/" "$CONTROL/app.env"
    mkdir -p "$DATA/models/moe"
    compose up -d --no-build --no-deps api || die "$(message up_failed)"
}

start() {
    local mode="${1:-start}"
    command -v docker >/dev/null || die "$(message install_docker)"
    docker info >/dev/null 2>&1 || die "$(message docker_unavailable)"
    docker compose version >/dev/null 2>&1 || die "$(message missing_compose)"
    require_catalog
    if [[ "$mode" == start && -f "$CONTROL/app.env" ]]; then
        local running changed up=(up -d --no-build)
        running=$'\n'"$(compose ps --services --filter status=running api worker)"$'\n'
        # e.g. the port was taken: the worker runs, the API never did
        if [[ "$running" == *$'\nworker\n'* && "$running" != *$'\napi\n'* && -n "$UNFLATTEN_REQUESTED_PORT" \
              && "$(saved_value UNFLATTEN_APP_PORT)" != "$PORT" ]]; then
            move_api
            running+=$'api\n'
        fi
        changed="$(differences)"
        if [[ "$running" == *$'\napi\n'* || "$running" == *$'\nworker\n'* ]]; then
            # A conversion may be running: nothing is rebuilt or recreated.
            read_saved_port
            if [[ -n "$changed" ]]; then
                printf 'Unflatten W: %s %s\n' "$(message outdated)" "${changed//$'\n'/, }" >&2
                [[ "$running" != *$'\napi\n'* ]] || open_app
                keep_message_in_view
                return
            fi
            if [[ "$running" != *$'\napi\n'* || "$running" != *$'\nworker\n'* ]]; then
                # compose would make a missing directory as root
                mkdir -p "$DATA/models/moe"
                # Start the missing service without replacing a live one.
                compose "${up[@]}" --no-recreate
            fi
            open_app
            return
        fi
        if [[ -z "$changed" ]] && has_saved_sandbox; then
            read_saved_port
            mkdir -p "$DATA/models/moe"
            # Nothing runs, so compose may recreate containers, e.g. after the folder moved.
            compose "${up[@]}"
            open_app
            return
        fi
    fi
    consent
    command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 || die "$(message gpu_unavailable)"
    configure
    printf '%s\n' "$(message preparing)"
    compose config --quiet
    # Before the build: a source that changes while it runs is noticed next time.
    local built
    built="$(build_id)"
    compose build
    local sandbox_id
    sandbox_id="$(docker image inspect --format '{{.Id}}' unflatten-w-app-pdf-sandbox:1.1)"
    [[ "$sandbox_id" =~ ^sha256:[0-9a-f]{64}$ ]] || die "$(message sandbox_unverified)"
    printf 'UNFLATTEN_APP_SANDBOX_IMAGE=%s\n' "$sandbox_id" >> "$CONTROL/app.env"
    compose run --rm --no-deps --entrypoint python3 api -c \
      'from unflatten.service.models_config import load_models_config; load_models_config("/config/models.json")'
    compose up -d --force-recreate || die "$(message up_failed)"
    # Only now: a start that failed is not an installed version.
    printf 'UNFLATTEN_APP_BUILD_ID=%s\nUNFLATTEN_APP_CATALOG=%s\n' \
        "$built" "$(catalog_name)" >> "$CONTROL/app.env"
    open_app
    wait_until_ready
}

has_saved_sandbox() {
    # Do not source a dotenv file as shell code.
    local line
    while IFS= read -r line; do
        [[ "$line" =~ ^UNFLATTEN_APP_SANDBOX_IMAGE=sha256:[0-9a-f]{64}$ ]] && return 0
    done < "$CONTROL/app.env"
    return 1
}

reset_password() {
    [[ -f "$CONTROL/app.env" ]] || die "$(message not_configured)"
    compose run --rm --no-deps --entrypoint python3 api \
      -m unflatten.service.web_auth_cli reset-password --data-dir "$DATA"
}

case "${1:-start}" in
    configure) check_options; configure ;;
    start) check_options; start ;;
    restart) check_options; start restart ;;
    reset-password) reset_password ;;
    stop) [[ -f "$CONTROL/app.env" ]] || die "$(message not_configured)"; compose down ;;
    status) [[ -f "$CONTROL/app.env" ]] || die "$(message not_configured)"; compose ps ;;
    logs) [[ -f "$CONTROL/app.env" ]] || die "$(message not_configured)"; compose logs -f api worker ;;
    *) die "$(message usage)" ;;
esac
