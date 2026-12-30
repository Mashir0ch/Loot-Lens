---
name: agent-economy
description: Use RTK for verbose terminal output, a local Graphify code index for cross-file lookups, and optional Serena for semantic edits.
---
# Local token-saving tools

Read AGENT_MEMORY.md only when continuing related work. Use ordinary targeted search for a known function; don't build a graph just to change one line.

- Setup (Linux x86_64/ARM64): `bash tools/agent-tools.sh setup`. Installs pinned RTK OSS 1.4.0 (verified SHA256) and Graphify 0.9.138 in the local ignored directory. If unavailable/offline, continue with ordinary commands; don't retry installation every time.
- Use `bash tools/agent-tools.sh rtk git status`, `... rtk git diff --stat`, `... rtk test node --test ...`, `... rtk err COMMAND ...` for verbose commands. Check exit status and read original failure logs when needed. Never filter security diagnostics or use RTK to hide errors. `... rtk gain --format json` gives estimated shell-output savings, not Codex usage saved. Existing compact dev-check scripts can be used directly.
- For architecture/call chains: `bash tools/agent-tools.sh graphify update .` builds locally without LLM. Then `... graphify def NAME`, `... graphify callers NAME`, `... graphify outline FILE`, or `... graphify query "question" --budget 600`. Verify exact source and current commit; graph can miss edges. Refresh after material code changes when the next task needs it; no watchers.
- Serena 2.1.0 is optional for symbol-level edits/reference lookup when Graphify is insufficient. Install `bash tools/agent-tools.sh setup-serena`. In a Codex CLI environment that supports MCP, configure a local stdio server with command `bash` and arguments `[absolute-project-path/tools/agent-tools.sh, serena, start-mcp-server, --context, codex, --project, absolute-project-path, --enable-web-dashboard, false, --open-web-dashboard, false]`. MCP registration belongs to that environment; don't assume ChatGPT cloud loads it. Use only one semantic navigation route per lookup.
- No transparent API proxy, telemetry/pipeline integrations, public tunnels, hosted Graphify/Spanner DB, or semantic extraction of screenshots/documents. Don't send code or credentials to outside providers. Keep indexes and tool installs local and ignored. No automatic release for tool setup.
