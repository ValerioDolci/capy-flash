#!/usr/bin/env bash
# capy-flash app installer (alpha): downloads the app from the repository, adds its icon and opens its window.
# It installs no engine and no model: the app does that, after looking at this computer. Linux and macOS, nothing
# system-wide, no sudo. Run it again to update the app; settings and conversations stay.
#
#   curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/app/install.sh | bash
#   wget -qO- https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/app/install.sh | bash
#
# Options, after `bash -s --`:
#   --version vX.Y.Z   the app of that release (default: the main branch)
#   --archive FILE     a .tar.gz of the repository already here (a release's "Source code"), instead of downloading
#   --no-open          install only
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: install.sh [--version vX.Y.Z] [--archive FILE] [--no-open]
  --version vX.Y.Z   the app of that release (default: the main branch)
  --archive FILE     a .tar.gz of the repository already here, instead of downloading
  --no-open          install only
USAGE
}

fetch() { # URL FILE
  if command -v curl > /dev/null 2>&1; then curl -fsSL --retry 3 -o "$2" "$1"
  else wget -q -O "$2" "$1"; fi
}

# In a function called on the last line: a script cut short on its way through the pipe does nothing.
main() {
  local ref=refs/heads/main archive="" open=1 top launcher
  while [ $# -gt 0 ]; do
    case $1 in
      --version) ref=refs/tags/${2:?--version needs a release tag}; shift 2 ;;
      --archive) archive=${2:?--archive needs a file}; shift 2 ;;
      --no-open) open=0; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "install.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
  done

  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  if [ -z "$archive" ]; then
    echo "capy-flash app: downloading"
    archive=$tmp/capy-flash.tar.gz
    fetch "https://codeload.github.com/ValerioDolci/capy-flash/tar.gz/$ref" "$archive"
  fi
  top=$(tar -tzf "$archive" | sed -n '1s,/.*,,p')
  tar -xzf "$archive" -C "$tmp" "$top/app"
  "$tmp/$top/app/launch/capy-app" --install

  if [ "$(uname -s)" = Darwin ]; then
    if [ "$open" = 1 ]; then open "$HOME/Applications/capy-flash.app"; fi
    echo "capy-flash app: ready. Next time open capy-flash from ~/Applications."
    return
  fi
  launcher=${XDG_DATA_HOME:-$HOME/.local/share}/capy-flash/app/launch/capy-app
  if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || grep -qi microsoft /proc/version 2> /dev/null; then
    # No desktop, or WSL2: the browser is somewhere else.
    echo "capy-flash app: ready. Start it with the line below and open the address it prints in your browser:"
    echo "  $launcher --no-window"
    return
  fi
  if [ "$open" = 1 ]; then nohup "$launcher" > /dev/null 2>&1 < /dev/null & fi
  echo "capy-flash app: ready. Next time open capy-flash from the applications menu, or run"
  echo "  $launcher"
}

main "$@"
