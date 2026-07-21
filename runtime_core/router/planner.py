"""
Request Planner — capability-based execution plans.

Instead of keyword→tool maps, uses capabilities that match multiple triggers:
    CompileCapability ← build|cargo|make|cmake|compile|构建
"""

from __future__ import annotations
import re
from typing import Optional

_STEP_SPLITTERS = re.compile(r"(并且|然后|再|同时|and then|then|also|又|之后|接着|随后)")

# Capability → triggers → plan steps
CAPABILITIES = [
    {
        "name": "CompileCapability",
        "triggers": ["build", "cargo", "make", "cmake", "compile", "编译", "构建", "构建项目"],
        "plan": [{"tool": "terminal.run"}, {"tool": "terminal.check_output"}],
    },
    {
        "name": "DeployCapability",
        "triggers": ["deploy", "release", "发布", "部署"],
        "plan": [{"tool": "terminal.run"}, {"tool": "terminal.check_output"}],
    },
    {
        "name": "TestCapability",
        "triggers": ["test", "testing", "测试", "运行测试"],
        "plan": [{"tool": "terminal.run"}, {"tool": "terminal.check_output"}],
    },
    {
        "name": "PRCapability",
        "triggers": ["pr", "pull request", "pull_request"],
        "plan": [{"tool": "github.search_pr"}, {"tool": "github.get_reviews"}],
    },
    {
        "name": "IssueCapability",
        "triggers": ["issue", "issues"],
        "plan": [{"tool": "github.search_issues"}, {"tool": "github.get_issue"}],
    },
    {
        "name": "CommitCapability",
        "triggers": ["commit", "提交代码", "push"],
        "plan": [{"tool": "terminal.run"}, {"tool": "github.commit"}],
    },
    {
        "name": "SearchCapability",
        "triggers": ["search", "搜索", "查", "找", "research"],
        "plan": [{"tool": "web_search"}, {"tool": "web_extract"}],
    },
    {
        "name": "PriceCapability",
        "triggers": ["price", "价格", "行情", "eth", "btc"],
        "plan": [{"tool": "web_search"}, {"tool": "web_extract"}],
    },
    {
        "name": "GridCapability",
        "triggers": ["grid", "网格", "策略"],
        "plan": [{"tool": "terminal.run"}, {"tool": "web_search"}],
    },
    {
        "name": "ImageCapability",
        "triggers": ["画图", "生成图片", "image", "generate image"],
        "plan": [{"tool": "image_generate"}],
    },
    {
        "name": "SlackCapability",
        "triggers": ["slack", "发slack", "发消息"],
        "plan": [{"tool": "slack.post_message"}],
    },
    {
        "name": "EmailCapability",
        "triggers": ["email", "发邮件", "send email"],
        "plan": [{"tool": "email.send"}],
    },
    {
        "name": "SummaryCapability",
        "triggers": ["总结", "摘要", "summarize", "summary"],
        "plan": [{"tool": "web_extract"}, {"tool": "terminal.run"}],
    },
    {
        "name": "BackupCapability",
        "triggers": ["备份", "backup", "zip", "tar"],
        "plan": [{"tool": "terminal.run"}],
    },
]

# Composition rules: when two capabilities co-occur, suggest a DAG
COMPOSITION_RULES = [
    ({"PRCapability", "SlackCapability"}, [
        {"parallel": ["github.search_pr", "github.get_reviews"]},
        {"after": ["slack.post_message"]},
    ]),
    ({"PRCapability", "EmailCapability"}, [
        {"tool": "github.search_pr"},
        {"after": ["email.send"]},
    ]),
    ({"SearchCapability", "CompileCapability"}, [
        {"tool": "web_search"},
        {"after": ["execute_code"]},
    ]),
    ({"TestCapability", "CompileCapability"}, [
        {"tool": "terminal.run"},
        {"after": ["terminal.run"]},
    ]),
]


def detect_capabilities(text: str) -> list[dict]:
    """Match input against capability triggers. Returns matched capabilities."""
    t = text.lower().strip()
    matched = []
    for cap in CAPABILITIES:
        for trigger in cap["triggers"]:
            if trigger in t:
                matched.append(cap)
                break
    return matched


def detect_plan(user_input: str) -> Optional[list]:
    """Detect multi-step plan. Returns DAG or linear plan."""
    t = user_input.lower().strip()
    steps = _STEP_SPLITTERS.split(t)
    
    all_tools = []
    tool_set = set()
    
    for step in steps:
        step = step.strip()
        if not step or len(step) < 2:
            continue
        if step in ("并且","然后","再","同时","and then","then","also","又","之后","接着","随后"):
            continue
        
        caps = detect_capabilities(step)
        for cap in caps:
            for entry in cap["plan"]:
                tool = entry.get("tool", "")
                if tool and tool not in tool_set:
                    all_tools.append(entry)
                    tool_set.add(tool)
    
    # Check composition rules
    matched_names = {c["name"] for c in detect_capabilities(t)}
    for triggers, dag in COMPOSITION_RULES:
        if triggers.issubset(matched_names):
            return dag
    
    if len(all_tools) >= 2:
        return all_tools
    
    # Single capability
    caps = detect_capabilities(t)
    if caps:
        return caps[0]["plan"]
    
    return None


def format_plan_hint(plan: list) -> str:
    if not plan:
        return ""
    lines = ["## Suggested Execution Plan", "This request needs multiple steps. Suggested order:"]
    for i, step in enumerate(plan):
        if isinstance(step, dict):
            if "parallel" in step:
                lines.append("  Step %d (parallel): %s" % (i+1, ", ".join(step["parallel"])))
            elif "after" in step:
                lines.append("  Step %d: %s (after previous)" % (i+1, ", ".join(step["after"])))
            elif "tool" in step:
                lines.append("  Step %d: %s" % (i+1, step["tool"]))
    return "\n".join(lines)
