# Using the application

All commands are run from the top of the repository. `Start.sh` and `Spustit.sh`
are the same program.

## Commands

| command | what it does |
|---|---|
| `./Start.sh` | starts the application; the first time it builds it, downloads the model and waits until the model is ready |
| `./Start.sh restart` | rebuilds and recreates the services; use it after an update or a changed setting |
| `./Start.sh stop` | stops it; your data stays |
| `./Start.sh status` | shows the containers |
| `./Start.sh logs` | follows the logs |
| `./Start.sh reset-password` | sets a new password if you forgot it |

Start and restart wait until the model process is ready. They fail, and print its
last lines, when it restarts more than three times or is not ready after an hour.
For a slow network give it longer:
`UNFLATTEN_APP_READY_TIMEOUT_SECONDS=14400 ./Start.sh restart`.
A plain `./Start.sh` notices an update, a changed model list or a new setting. While the application is running it
changes nothing and asks you to run `./Start.sh restart`, after a running
conversion has finished. When it is stopped, it builds and starts the new version.

## Settings

| variable | meaning |
|---|---|
| `UNFLATTEN_APP_DATA_DIR` | where accounts, jobs, results and the model are kept; default `~/.local/share/unflatten-w-app-1.0` |
| `UNFLATTEN_APP_PORT` | port on this computer; default 8421, saved on first start |
| `UNFLATTEN_APP_LANG` | `en` or `sk`, language of the terminal messages |
| `UNFLATTEN_ACCEPT_ROOTFUL_SOCKET=1` | your consent to the Docker socket access, for unattended installation |
| `UNFLATTEN_APP_NONINTERACTIVE=1` | never ask a question |

The launcher keeps its own settings and the optional download token next to the
data directory, in `<data directory>.launcher`. Remove that directory's file
`docker-consent` to take your consent back, then run `./Start.sh stop`.

## Models

The web interface lists the models. **Unflatten W Dense 1.0** is downloaded from
Hugging Face and needs nothing from you. Choose a model for a conversion on the
Convert page, load one onto the GPU on the Models page, and set the default model
in Settings. One model is on the GPU at a time; switching takes a while.

### Unflatten W MoE from a local package

Unflatten W MoE is not published. If you have its package, which is a directory
with `manifest.json` and the files it names:

1. Copy it to `<data directory>/models/moe`, so that
   `~/.local/share/unflatten-w-app-1.0/models/moe/manifest.json` exists with the
   default data directory. The files must be readable by you.
2. Run `./Start.sh restart`.

Both models are then in the web interface. Without that file, the list holds
Unflatten W Dense 1.0 only.

In Settings, "Reading speed-up" chooses no speed-up, n-gram, or n-gram with
DFlash 2 for Unflatten W MoE; DFlash 2 is shown as not available yet.

Unflatten W MoE needs a card with about 17 GiB of free memory; the app does not
load it on a card with less.

Memory, measured on a data-centre GPU with ten documents (34 pages) in the
default reading mode:

| model | GPU memory in use, at most | GPU memory reserved | main memory |
|---|---|---|---|
| Unflatten W MoE, complete package | 14.5 GiB | 16.8 GiB | 14.6 GiB |
| Unflatten W Dense 1.0 | 12.4 GiB | 14.4 GiB | not measured |

With less free memory than the Dense row, Dense 1.0 can read with
`UNFLATTEN_KV_CACHE_MODE=bf16_dynamic`: 11.8 GiB in use and 12.1 GiB reserved,
about 1.8 times slower, the same result. It does not lower what a start asks
for: the model process picks a model only when about 13.3 GiB are free. It is
for Dense 1.0 only; Unflatten W MoE needs the default.

## Options for Unflatten W MoE

Give a variable when you run `./Start.sh restart`, for example
`UNFLATTEN_LOOP_CUT=off ./Start.sh restart`. It is saved and used from then on.
The value `default` removes the saved one, so that the package decides again:
`UNFLATTEN_LOOP_CUT=default ./Start.sh restart`. With nothing saved, a complete
MoE package, which carries a table reader, turns the options below on; a package
without a table reader, such as Dense 1.0, leaves them off.

Each takes `off` or `default`, the speed-up also `ngram`:

- `UNFLATTEN_TABLE_READER=off`: no second reading of tables, and no layout model
  next to it.
- `UNFLATTEN_TABLE_READER_DRAFT=off`: the table reader does not check the main
  model's tables several tokens at a time. Reading is slower; a few answers
  differ.
- `UNFLATTEN_TABLE_REPAIR=off`: without the rules that keep table readings which
  would otherwise be discarded.
- `UNFLATTEN_STORY_RULES=off`: text stays where the model put it, in the body or
  in the header and footer.
- `UNFLATTEN_LOOP_CUT=off`: a page on which the model repeats itself fails
  instead of giving the part before the repetition.
- `UNFLATTEN_SPECULATOR=off`: no `ngram` speed-up.

## Other saved settings

Saved and removed the same way, for either model:

| variable | values | meaning |
|---|---|---|
| `UNFLATTEN_WEB_UI` | `spa`, `none`, `default` | `none` serves the API without the application pages; default `spa` |
| `UNFLATTEN_KV_CACHE_MODE` | `bf16_dynamic`, `default` | the memory saving described under Models, Dense 1.0 only |
| `UNFLATTEN_LOOP_GUARD` | `bundle`, `v2`, `v3`, `default` | which guard stops a model that repeats itself; default `v3`, `bundle` takes the one the model package names |

The launcher checks these values and those above before it saves or starts
anything. Another value, also one already in its settings file, is refused with
the command that removes it, and nothing changes.

## Where your data is

Accounts, jobs, results and the downloaded model are in the data directory, and
belong to your user. Stopping and rebuilding keep them.

## Reaching the application from another machine

It listens on 127.0.0.1 only. Use an SSH tunnel or an authenticated TLS proxy.
The API is described in [API.md](API.md).

## Tests

With Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev --group ml --group server
PYTHONPATH=src uv run pytest
cd web && npm ci && npm run verify
```
