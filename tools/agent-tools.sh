#!/usr/bin/env bash
# Optional, project-local agent utilities. No global hooks, API proxy or credentials.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="${AGENT_TOOLS_DIR:-$repo/.agent-tools}"
mkdir -p "$root/bin" "$root/cache" "$root/uv" "$root/state"
root="$(cd "$root" && pwd)"
export UV_TOOL_DIR="$root/uv" UV_TOOL_BIN_DIR="$root/bin" UV_CACHE_DIR="$root/cache"
export XDG_DATA_HOME="$root/state/data" XDG_CONFIG_HOME="$root/state/config" XDG_CACHE_HOME="$root/state/cache"
export SERENA_HOME="$root/state/serena"
export PATH="$root/bin:$PATH"

install_rtk() {
  if [[ -x "$root/bin/rtk" ]] && [[ "$("$root/bin/rtk" --version)" == "rtk 1.4.0" ]]; then return; fi
  case "$(uname -s):$(uname -m)" in
    Linux:x86_64) arch=x86_64; digest=73a40ba6c7a1c4d2dc92f59976dfb043203e52d714d20efc906297a254a7a838 ;;
    Linux:aarch64|Linux:arm64) arch=aarch64; digest=0e36be83aaffe3e7d035547b5c7bd496c27c9b1d0956353ed47fcae39f9f3f08 ;;
    *) echo "RTK: setup script supports Linux x86_64/ARM64; use the official release on other systems." >&2; return 2 ;;
  esac
  asset="rtk-oss-$arch-unknown-linux-musl.tar.gz"
  tmp="$(mktemp -d "$root/cache/rtk.XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN
  curl -fsSL --connect-timeout 10 --max-time 90 "https://github.com/rtk-ai/rtk/releases/download/v1.4.0/$asset" -o "$tmp/rtk.tar.gz"
  printf '%s  %s\n' "$digest" "$tmp/rtk.tar.gz" | sha256sum --check
  tar -xOzf "$tmp/rtk.tar.gz" rtk > "$tmp/rtk"
  chmod 755 "$tmp/rtk"
  [[ "$("$tmp/rtk" --version)" == "rtk 1.4.0" ]]
  mv "$tmp/rtk" "$root/bin/rtk"
  rm -rf "$tmp"; trap - RETURN
}
install_graphify() {
  if [[ -x "$root/bin/graphify" ]] && [[ "$("$root/bin/graphify" --version)" == "graphify 0.9.138" ]]; then return; fi
  command -v uv >/dev/null || { echo "Install uv first (https://docs.astral.sh/uv/)." >&2; return 2; }
  uv tool install --python "$(command -v python3)" graphifyy==0.9.138
}
install_serena() {
  if [[ -x "$root/bin/serena" ]] && [[ "$("$root/bin/serena" --version)" == "Serena 2.1.0" ]]; then return; fi
  command -v uv >/dev/null || { echo "Install uv first." >&2; return 2; }
  uv tool install --python "$(command -v python3)" serena-agent==2.1.0
}
need() { [[ -x "$root/bin/$1" ]] || { echo "$1 is not installed here; run bash tools/agent-tools.sh setup (Serena: setup-serena)." >&2; exit 2; }; }
case "${1:-}" in
  setup) install_rtk; install_graphify; "$root/bin/rtk" --version; "$root/bin/graphify" --version ;;
  setup-serena) install_serena; "$root/bin/serena" --version ;;
  rtk) shift; need rtk; exec "$root/bin/rtk" "$@" ;;
  graphify) shift; need graphify; exec "$root/bin/graphify" "$@" ;;
  serena) shift; need serena; exec "$root/bin/serena" "$@" ;;
  status) for t in rtk graphify serena; do if [[ -x "$root/bin/$t" ]]; then "$root/bin/$t" --version; else echo "$t: not installed"; fi; done ;;
  *) echo "Usage: bash tools/agent-tools.sh setup|setup-serena|status|rtk ...|graphify ...|serena ..." >&2; exit 2 ;;
esac
