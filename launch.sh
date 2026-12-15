#!/bin/sh
# Starts DriveCycle Studio (Linux; on a Mac, "Launch DriveCycle Studio.command" runs this too).
# The first start installs it into .venv in this folder. Closing the browser window stops it.
cd "$(dirname "$0")" || exit 1
# A double-click does not always get the PATH that a terminal has
PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"
py=.venv/bin/python
stamp=.venv/installed-from
supported='import sys; sys.exit(sys.version_info < (3, 11))'

fail() {
  printf '\n%s\n' "$1" >&2
  if [ -t 0 ]; then printf 'Press Return to close this window. ' >&2; read -r _; fi
  exit 1
}

# Set up again if the dependencies changed or the folder was moved
want=$(pwd; cat pyproject.toml)
if [ ! -x "$py" ] || [ "$want" != "$(cat "$stamp" 2>/dev/null)" ]; then
  echo "Setting up DriveCycle Studio. This happens once and takes a minute or two."
  # Skip package versions published in the last 7 days: a hijacked release is usually caught by then
  week_ago=$(date -u -v-7d +%Y-%m-%d 2>/dev/null || date -u -d '7 days ago' +%Y-%m-%d 2>/dev/null)
  if [ -n "$week_ago" ]; then
    export UV_EXCLUDE_NEWER="${UV_EXCLUDE_NEWER:-$week_ago}" PIP_UPLOADED_PRIOR_TO="${PIP_UPLOADED_PRIOR_TO:-$week_ago}"
  fi
  if ! "$py" -c "$supported" 2>/dev/null; then
    rm -rf .venv
    if command -v uv >/dev/null; then
      uv venv --python '>=3.11' .venv || fail "Could not create the Python environment."
    else
      for base in python3 python3.14 python3.13 python3.12 python3.11 ''; do
        [ -z "$base" ] || ! "$base" -c "$supported" 2>/dev/null || break
      done
      [ -n "$base" ] || fail "DriveCycle Studio needs Python 3.11 or newer: https://www.python.org/downloads/"
      "$base" -m venv .venv || fail "Could not create the Python environment."
    fi
  fi
  if command -v uv >/dev/null; then
    uv pip install --python "$py" -e . || fail "The installation failed. Check the network connection and try again."
  else
    "$py" -m pip --version >/dev/null 2>&1 || "$py" -m ensurepip
    "$py" -m pip install -e . || fail "The installation failed. Check the network connection and try again."
  fi
  printf '%s\n' "$want" > "$stamp"
fi

"$py" -m drivecycle_gen.cli ui --app "$@" || fail "DriveCycle Studio stopped with an error (see above)."
