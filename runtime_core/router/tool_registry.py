"""
Tool Registry — tools grouped by capability, not by name.

Instead of listing every tool individually (terminal, read_file, write_file...),
group them by capability: Browser, File, Code, Web, etc.

Router first sees the groups. When a group is needed, its tools are expanded.
This is far more compact and stable than listing 28 tool names.
"""

from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

# Tool groups by capability
TOOL_GROUPS: dict[str, dict[str, str | list[str]]] = {
    "Terminal": {
        "desc": "Run shell commands",
        "tools": ["terminal"],
    },
    "File": {
        "desc": "Read/write/search files, patch",
        "tools": ["read_file", "write_file", "search_files", "patch"],
    },
    "Browser": {
        "desc": "Navigate, click, type, screenshot, scroll, analyze",
        "tools": ["browser_navigate", "browser_click", "browser_type",
                  "browser_snapshot", "browser_vision", "browser_scroll",
                  "browser_console", "browser_press", "browser_get_images",
                  "browser_back"],
    },
    "Web": {
        "desc": "Search web, extract page content",
        "tools": ["web_search", "web_extract"],
    },
    "Code": {
        "desc": "Run Python, delegate subagents",
        "tools": ["execute_code", "delegate_task"],
    },
    "System": {
        "desc": "Memory, session, skills, cron, TTS, vision",
        "tools": ["memory", "session_search", "skill_view", "skill_manage",
                  "cronjob", "text_to_speech", "vision_analyze"],
    },
    "Creative": {
        "desc": "Generate images from text",
        "tools": ["image_generate"],
    },
}

# MCP server groups
MCP_GROUPS: dict[str, dict[str, str | list[str]]] = {
    "Chrome DevTools": {
        "desc": "Browser automation via CDP protocol",
        "servers": ["chrome-devtools"],
        "tools": [],
    },
    "Codex": {
        "desc": "Codex CLI coding agent integration",
        "servers": ["codex"],
        "tools": [],
    },
    "OpenHuman": {
        "desc": "Control OpenHuman desktop app",
        "servers": ["openhuman"],
        "tools": [],
    },
    "CUA Driver": {
        "desc": "Desktop GUI automation agent",
        "servers": ["cua-driver"],
        "tools": [],
    },
}

# Intent → which tool groups to load
INTENT_TO_GROUPS: dict[str, list[str]] = {
    "chat":    [],
    "coding":  ["Terminal", "File", "Code", "System", "Codex"],
    "github":  ["Terminal", "File", "System", "Codex"],
    "trading": ["Terminal", "System", "Web"],
    "search":  ["Web", "Terminal", "System"],
    "system":  ["Terminal", "File", "System", "Chrome DevTools"],
    "tool":    ["Terminal", "File", "Browser", "Web", "Code",
                "System", "Creative", "Chrome DevTools", "Codex",
                "OpenHuman", "CUA Driver"],
}

# Intent → which MCP groups to load
INTENT_TO_MCP_GROUPS: dict[str, list[str]] = {
    "chat":    [],
    "coding":  ["Codex"],
    "github":  ["Codex"],
    "trading": [],
    "search":  [],
    "system":  ["Chrome DevTools"],
    "tool":    ["Chrome DevTools", "Codex", "CUA Driver", "OpenHuman"],
}


def format_tool_manifest() -> str:
    """Build compact group-level tool index (~150 tokens)."""
    lines = ["## Tools (by capability)", ""]
    for name, group in sorted(TOOL_GROUPS.items()):
        lines.append("  %s: %s" % (name, group["desc"]))
    if MCP_GROUPS:
        lines.extend(["", "## MCP Servers"])
        for name, group in sorted(MCP_GROUPS.items()):
            lines.append("  %s: %s" % (name, group["desc"]))
    return "\n".join(lines)


def tools_for_intent(intent: str) -> list[str]:
    """Expand intent → tool groups → individual tool names."""
    group_names = INTENT_TO_GROUPS.get(intent, [])
    tools = []
    for gname in group_names:
        group = TOOL_GROUPS.get(gname)
        if group:
            tools.extend(group["tools"])
    return sorted(set(tools))


def mcp_for_intent(intent: str) -> list[str]:
    """Return MCP server names for intent."""
    group_names = INTENT_TO_MCP_GROUPS.get(intent, [])
    servers = []
    for gname in group_names:
        group = MCP_GROUPS.get(gname)
        if group:
            servers.extend(group["servers"])
    return sorted(set(servers))


def filter_tool_schemas(all_schemas: dict[str, str], intent: str, max_tokens: int = 2000) -> dict[str, str]:
    """Filter tools by intent, budget-constrained."""
    if intent == "chat":
        return {}
    needed = set(tools_for_intent(intent))
    if not needed:
        return {}
    filtered = {}
    used = 0
    for name, schema in all_schemas.items():
        if name in needed:
            cost = len(schema) // 4 + 1
            if used + cost <= max_tokens:
                filtered[name] = schema
                used += cost
    return filtered


def filter_mcp_tools(all_mcp: dict[str, dict], intent: str) -> dict[str, dict]:
    """Filter MCP tools by intent."""
    if intent == "chat":
        return {}
    needed_servers = set(mcp_for_intent(intent))
    return {s: t for s, t in all_mcp.items() if s in needed_servers}
