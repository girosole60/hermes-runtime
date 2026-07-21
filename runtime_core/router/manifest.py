"""
Compact Skill Manifest — a 2-line-per-skill index used by the Intent Router.

Each skill is represented as:
    category/name: ~10 words description

The manifest fits in ~600 tokens for 200+ skills, vs ~20k+ tokens for full descriptions.
"""

from __future__ import annotations
import logging
from typing import Optional
import re

logger = logging.getLogger(__name__)

# Skill categories that are never relevant for the user's workflow
EXCLUDED_CATEGORIES: set[str] = {
    "academic", "blender", "creative", "design", "game-development",
    "gis", "godot", "hr", "legal", "marketing", "paid-media",
    "roblox-studio", "sales", "security", "spatial-computing",
    "supply-chain", "unity", "unreal-engine", "support",
    "deployment", "article-illustrator",
}

# Skill category to brief description for manifest
CATEGORY_DESC: dict[str, str] = {
    "engineering": "coding, debugging, system design",
    "github": "PRs, issues, repos, code review",
    "trading": "binance, alpaca, grid trading",
    "finance": "accounting, tax, investment research",
    "autonomous-ai-agents": "ai agent orchestration, tools",
    "content": "video/audio processing, knowledge ingestion",
    "data-extraction": "export data from sources",
    "data-science": "jupyter, data analysis",
    "ecommerce": "CS operations, order management",
    "email": "send/receive email via CLI",
    "hermes": "Hermes agent configuration",
    "media": "youtube transcripts, audio",
    "mlops": "LLM serving, model evaluation",
    "node": "Node.js development",
    "productivity": "macOS tools, docs, calendar",
    "project-management": "task tracking, meetings",
    "react": "React frontend development",
    "research": "web research, paper analysis",
    "rust": "Rust development",
    "scraping": "web scraping, data extraction",
    "social-media": "X/Twitter posting",
    "software-development": "planning, debugging, testing",
    "troubleshooting": "debug tooling issues",
    "typescript": "TypeScript development",
    "web-automation": "browser automation, export",
    "chrome-automation": "chrome browser control",
    "ai-agents": "voice assistant, whatsapp bots",
    "commodities": "commodity price data",
    "computer-use": "desktop automation",
}

# Strict intent-to-category mapping
INTENT_CATEGORIES: dict[str, list[str]] = {
    "chat": [],
    "coding": [
        "engineering", "software-development", "node", "typescript", "react", "rust",
        "autonomous-ai-agents", "github",
    ],
    "github": ["github", "engineering"],
    "trading": ["trading", "finance", "commodities"],
    "search": ["research"],
    "system": ["hermes", "productivity", "troubleshooting"],
    "tool": ["all"],
}

INTENT_DESCRIPTIONS: dict[str, str] = {
    "chat": "No tools needed. Direct conversation.",
    "coding": "Write, debug, or review code. GitHub, engineering skills.",
    "github": "Pull requests, issues, CI, code review.",
    "trading": "Binance, Alpaca, grid trading, finance analysis.",
    "search": "Web research, scrape data, find information.",
    "system": "Hermes config, macOS tools, troubleshooting.",
    "tool": "Use any available tool or skill.",
}

ROUTER_INTENTS = list(INTENT_DESCRIPTIONS.keys())


def load_skill_manifest() -> dict[str, list[tuple[str, str]]]:
    """Scan ~/.hermes/skills/ and build a compact manifest.
    
    Returns: {category: [(name, short_description), ...]}
    Each description is ~10 words max.
    """
    try:
        from tools.skills_tool import _find_all_skills
        skills = _find_all_skills()
    except Exception:
        skills = _manual_scan()
    
    if not skills:
        # Fallback: manual scan
        skills = _manual_scan()
    
    manifest: dict[str, list[tuple[str, str]]] = {}
    
    for skill in skills:
        cat = skill.get("category", "general") or "general"
        if cat in EXCLUDED_CATEGORIES:
            continue
        
        name = skill.get("name", "")
        desc = skill.get("description", "")
        
        # Compress description to ~10 words
        words = desc.split()
        if len(words) > 12:
            desc = " ".join(words[:10]) + "..."
        
        if cat not in manifest:
            manifest[cat] = []
        manifest[cat].append((name, desc))
    
    return manifest


def _manual_scan() -> list[dict]:
    """Fallback: scan skills directory manually."""
    import os
    from pathlib import Path
    
    skills_dir = Path.home() / ".hermes" / "skills"
    if not skills_dir.exists():
        return []
    
    result = []
    for sk_path in skills_dir.rglob("SKILL.md"):
        try:
            text = sk_path.read_text(encoding="utf-8")
            # Parse YAML frontmatter
            if not text.startswith("---"):
                continue
            _, body = text.split("---", 1)
            end = body.find("---")
            if end == -1:
                continue
            fm = body[:end]
            
            cat_parts = sk_path.relative_to(skills_dir).parent.parts
            cat = cat_parts[0] if cat_parts else "general"
            
            name = ""
            desc = ""
            for line in fm.split("\n"):
                line = line.strip()
                if line.startswith("name:"):
                    name = line.split(":", 1)[1].strip().strip("'\"")
                elif line.startswith("description:"):
                    desc = line.split(":", 1)[1].strip().strip("'\"")
            
            if name:
                result.append({"name": name, "category": cat, "description": desc})
        except Exception:
            continue
    
    return result


def format_manifest_for_prompt(manifest: dict[str, list[tuple[str, str]]]) -> str:
    """Format manifest as compact text (~600 tokens for 200 skills)."""
    lines = []
    for cat in sorted(manifest.keys()):
        cat_desc = CATEGORY_DESC.get(cat, "")
        header = f"  {cat}" + (f": {cat_desc}" if cat_desc else "")
        lines.append(header)
        if manifest[cat]:
            for name, desc in sorted(manifest[cat]):
                short_desc = desc[:60] if desc else ""
                if short_desc:
                    lines.append(f"    - {name}: {short_desc}")
                else:
                    lines.append(f"    - {name}")
    return "\n".join(lines)


def format_router_prompt() -> str:
    """Build the tiny Intent Router prompt (~200 tokens)."""
    lines = [
        "## Intent Router",
        "",
        "Classify the user's request into one intent. Return ONLY JSON.",
        "",
        "Intents:",
    ]
    for intent, desc in INTENT_DESCRIPTIONS.items():
        lines.append(f"  {intent}: {desc}")
    lines.extend([
        "",
        "Examples:",
        '  "帮我看看PR" → {"intent": "github", "reason": "pull request review"}',
        '  "你好" → {"intent": "chat", "reason": "greeting"}',
        '  "写个Python脚本" → {"intent": "coding", "reason": "write code"}',
        '  "查一下ETH价格" → {"intent": "trading", "reason": "crypto price"}',
        '  "帮我配置Hermes" → {"intent": "system", "reason": "hermes config"}',
        '  "搜索一下最近的AI新闻" → {"intent": "search", "reason": "web research"}',
        "",
        "Rules:",
        "- chat: greeting, small talk, confirmation ('好的', '继续', 'ok')",
        "- coding: write/edit/debug code, review PR, commit, push",
        "- github: PRs, issues, branches, CI, code review",
        "- trading: prices, portfolio, orders, grid, finance",
        "- search: find information, research topic, scrape website",
        "- system: hermes config, setup, tools, macos",
        "- tool: when intent is unclear, default to tool",
        "",
        'Return: {"intent": "<intent_name>", "reason": "<why>"}',
    ])
    return "\n".join(lines)
