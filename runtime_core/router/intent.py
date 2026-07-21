"""
Intent Router — classifies user input into an intent via RuleChain.

RuleChain order (fastest first, LLM last):
  1. Regex    — compile patterns (URLs, git remotes, shell commands)
  2. Path     — file/dir paths (projects, configs)
  3. URL      — http/git URLs
  4. Shell    — brew, pip, npm, cargo commands
  5. Keyword  — language-specific keywords
  6. LLM      — semantic fallback (only when above all miss)

Conversation Mode Lock: after first classification, the intent is locked
for subsequent turns. Only a detected topic shift triggers re-routing.

Router prompt: ~200 tokens. Output: ~30 tokens (JSON + policy).
"""

from __future__ import annotations
import json
import logging
import re
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ROUTER_PROMPT = """You are a query router. Return ONLY JSON.

Intents:
  chat: No tools needed. Direct conversation, greeting, confirmation.
  coding: Write, debug, review code. Engineering, GitHub.
  github: Pull requests, issues, CI, branches, code review.
  trading: Prices, orders, grid, portfolio, finance, crypto.
  search: Web research, find information, scrape data.
  system: Hermes config, setup, macos, troubleshooting.
  tool: Use any available tool. Default when intent is unclear.

Examples:
  "帮我看看PR" → {"intent": "github", "reason": "pull request review"}
  "你好" → {"intent": "chat", "reason": "greeting"}
  "写个Python脚本" → {"intent": "coding", "reason": "write code"}
  "ETH现在多少钱" → {"intent": "trading", "reason": "check crypto price"}
  "帮我配置Hermes" → {"intent": "system", "reason": "hermes config"}
  "搜索最近的AI新闻" → {"intent": "search", "reason": "web research"}
  "帮我编译这个项目" → {"intent": "coding", "reason": "compile project"}

Return: {"intent": "<name>", "reason": "<why>",
         "policy": {"memory": "light|full|none",
                    "tools": "all|filtered|none",
                    "budget": 2500|4000|8000|12000}}"""


@dataclass
class RouterPolicy:
    """Controls how the context compiler behaves for this intent."""
    memory: str = "light"      # light | full | none
    tools: str = "filtered"    # all | filtered | none
    history: int = 6           # last N turns to include
    budget: int = 8000         # total token budget

    @classmethod
    def for_intent(cls, intent: str) -> RouterPolicy:
        return _POLICY_MAP.get(intent, _POLICY_MAP["tool"])

    def to_dict(self) -> dict:
        return {"memory": self.memory, "tools": self.tools,
                "history": self.history, "budget": self.budget}


_POLICY_MAP: dict[str, RouterPolicy] = {
    "chat":    RouterPolicy("light", "none",     2,  2500),
    "coding":  RouterPolicy("full",  "filtered", 8, 12000),
    "github":  RouterPolicy("light", "filtered", 6,  8000),
    "trading": RouterPolicy("full",  "filtered", 6,  8000),
    "search":  RouterPolicy("none",  "all",      4,  6000),
    "system":  RouterPolicy("light", "filtered", 4,  6000),
    "tool":    RouterPolicy("full",  "all",      8, 12000),
}


@dataclass
class RouterResult:
    intent: str
    reason: str
    categories: list[str] = field(default_factory=list)
    policy: RouterPolicy = field(default_factory=lambda: RouterPolicy())
    confidence: float = 1.0  # 0.0–1.0, how sure the router is


class RuleChain:
    """Chain of rules. First match wins. Each rule is (name, callable)."""

    def __init__(self):
        self._rules: list[tuple[str, callable]] = []

    def add(self, name: str, fn: callable) -> RuleChain:
        self._rules.append((name, fn))
        return self

    def match(self, text: str) -> tuple[Optional[str], str]:
        for name, fn in self._rules:
            result = fn(text)
            if result:
                return result, name
        return None, "miss"


class IntentRouter:
    """Classifies user input — RuleChain + Conversation Mode Lock + Policy."""
    
    # ── Compiled regex patterns (one-time) ──
    _URL_RE = re.compile(r"^https?://", re.IGNORECASE)
    _GIT_RE = re.compile(r"^(git@|https?://github\.com/)", re.IGNORECASE)
    _SHELL_RE = re.compile(
        r"^(brew|pip|npm|pnpm|yarn|cargo|go\s+install|apt|gem)\s",
        re.IGNORECASE
    )
    _PATH_RE = re.compile(r"^(~/|/|\./|\.\./|[a-zA-Z]:\\|~/)")

    # ── Transition triggers (from non-chat → chat or topic shift) ──
    _TRANSITION_TO_CHAT = re.compile(
        r"^(你好|hi|谢谢|再见|bye|好了|可以了|没事|算了|聊聊|我们聊|聊聊天)",
        re.IGNORECASE
    )
    # Continuation words that should NOT trigger topic shift
    _CONTINUATION_WORDS = re.compile(
        r"^(继续|接着|然后|再|还|还有|另外|下一步|下一个|下一条|下一个)",
    )
    _TOPIC_SHIFT_PATTERNS = re.compile(
        r"^(换|切换|换个|转|转到|不说|换个话题|刚才不算|不谈)",
    )

    def __init__(self, llm_provider=None):
        self._llm = llm_provider
        
        # Conversation Mode Lock
        self._locked_intent: Optional[str] = None
        self._lock_turns: int = 0
        self._max_lock_turns: int = 15
        self._lock_just_expired: bool = False  # prevent immediate re-lock
        
        # Tracking
        self._last_intent: Optional[str] = None
        self._consecutive_chat: int = 0
        
        # Semantic cache: normalized text → result
        self._cache: dict[str, RouterResult] = {}
        
        # Build RuleChain
        self._rules = (
            RuleChain()
            .add("regex_url", self._rule_url)
            .add("regex_git", self._rule_git)
            .add("regex_shell", self._rule_shell)
            .add("regex_path", self._rule_path)
            .add("keyword", self._rule_keyword)
        )

    # ── RuleChain rules ──

    def _rule_url(self, text: str) -> Optional[str]:
        if self._URL_RE.search(text):
            return "search"
        return None

    def _rule_git(self, text: str) -> Optional[str]:
        # git clone or git@... → likely coding/github
        text_lower = text.lower()
        if "git clone" in text_lower or self._GIT_RE.search(text):
            return "github"
        return None

    def _rule_shell(self, text: str) -> Optional[str]:
        # brew install, npm install, pip install → system or coding
        if self._SHELL_RE.match(text):
            if any(w in text.lower() for w in ("install", "brew", "apt", "gem")):
                return "system"
            return "coding"
        # Common shell commands
        if text.split() and text.split()[0].lower() in (
            "cd", "ls", "cat", "grep", "find", "sed", "awk",
            "make", "cmake", "docker"
        ):
            return "coding"
        return None

    def _rule_path(self, text: str) -> Optional[str]:
        # ~/project/foo or /etc/config or ./src → likely coding/system
        if self._PATH_RE.match(text):
            return "coding"
        return None

    def _rule_keyword(self, text: str) -> Optional[str]:
        """Enhanced keyword matching with priority scoring."""
        t = text.lower().strip()
        
        # Chat patterns (exact match first)
        if t in ("你好", "hi", "hello", "早", "早安", "嗯", "ok", "好的",
                 "继续", "走了", "2", "d", "哦", "嗯嗯", "好", "行", "可以"):
            return "chat"
        if t in ("谢谢", "多谢", "辛苦", "感谢", "bye", "拜拜", "再见",
                 "聊聊", "辛苦了", "多谢", "再见", "拜拜"):
            return "chat"
        
        # Multi-word patterns (matched as substrings)
        if any(t.startswith(p) for p in ("谢谢", "再见", "拜拜", "没事",
                                          "算了", "可以的", "辛苦", "聊聊")):
            return "chat"
        
        # Priority keyword groups
        groups = [
            ("github", ["pr", "pull request", "issue", "review", "github",
                        "ci", "workflow", "merge request"]),
            ("trading", ["eth", "btc", "币安", "binance", "网格", "持仓",
                         "portfolio", "订单", "价格", "alpaca", "股票"]),
            ("search", ["搜索", "查", "找", "search", "research", "百度",
                        "google", "news", "新闻", "什么是", "介绍一下"]),
            ("system", ["配置", "设置", "安装", "setup", "config", "macos",
                        "环境", "hermes", "安装了", "系统"]),
            ("coding", ["写", "改", "修", "debug", "代码", "脚本", "函数",
                        "class", "import", "def ", "编译", "test", "测试",
                        "重构", "优化", "fix", "bug", "error"]),
        ]
        
        for intent, words in groups:
            if any(w in t for w in words):
                return intent
        
        return None

    # ── Main API ──

    def classify(self, user_input: str) -> RouterResult:
        """Classify with RuleChain + Cache + Conversation Lock."""

        # 0. Check topic shift (unlock)
        if self._locked_intent and self._detect_topic_shift(user_input):
            logger.debug("  topic shift detected, unlocking mode lock")
            self._locked_intent = None
            self._lock_turns = 0

        # 1. Mode lock: if locked, skip classification
        if self._locked_intent:
            self._lock_turns += 1
            if self._lock_turns >= self._max_lock_turns:
                logger.debug("  lock TTL expired (%d turns)", self._lock_turns)
                self._locked_intent = None
                self._lock_turns = 0
                self._lock_just_expired = True
                # Fall through to fresh classification
            else:
                # Lock boosts confidence (conviction from consistent behavior)
                lock_confidence = 0.85 + min(self._lock_turns / 60, 0.14)
                result = self._build_result(self._locked_intent, "mode lock",
                                            confidence=lock_confidence)
                self._last_intent = result.intent
                return result

        # 2. Semantic cache (normalized text)
        key = self._normalize(user_input)
        if key in self._cache:
            result = self._cache[key]
            self._update_tracking(result.intent)
            if result.intent == "chat":
                self._consecutive_chat += 1
            return result

        # 3. RuleChain fast path — high confidence
        intent, source = self._rules.match(user_input)
        if intent:
            # Confidence: regex/rule match = very sure, keyword = sure
            confidence = 0.95 if source in ("regex_url", "regex_git", "regex_shell") else 0.85
            result = self._build_result(intent, source, confidence=confidence)
        else:
            # LLM route — lower confidence
            result = self._llm_route(user_input)
            result.confidence = 0.7

        # 4. Map categories
        from router.manifest import INTENT_CATEGORIES
        result.categories = INTENT_CATEGORIES.get(result.intent, [])

        # 5. Lock mode (skip lock for chat, skip if just expired)
        if result.intent != "chat" and not self._lock_just_expired:
            self._locked_intent = result.intent
            self._lock_turns = 0
            logger.debug(f"  mode lock: {result.intent}")
        self._lock_just_expired = False

        # 6. Track
        self._update_tracking(result.intent)

        # 7. Cache
        self._cache[key] = result
        if len(self._cache) > 100:
            oldest = next(iter(self._cache))
            del self._cache[oldest]

        return result

    def _build_result(self, intent: str, reason: str, confidence: float = 1.0) -> RouterResult:
        policy = RouterPolicy.for_intent(intent)
        return RouterResult(intent=intent, reason=reason, policy=policy, confidence=confidence)

    def _normalize(self, text: str) -> str:
        """Normalize text for cache key: lowercase, strip, compress spaces."""
        t = text.lower().strip()
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r"[^\w\u4e00-\u9fff]", "", t)  # keep alphanumeric + CJK
        return t[:100]  # limit key length

    def _detect_topic_shift(self, text: str) -> bool:
        """Detect if the user is requesting a topic/intent change.
        
        Continuation words ('继续', '接着', etc.) are NOT topic shifts.
        """
        t = text.lower().strip()
        # Continuation — not a topic shift
        if self._CONTINUATION_WORDS.match(t):
            return False
        # Explicit transition to chat
        if self._TRANSITION_TO_CHAT.match(t):
            return True
        # Explicit shift keywords
        if self._TOPIC_SHIFT_PATTERNS.match(t):
            return True
        # If locked on coding, and user says something clearly not coding
        if self._locked_intent in ("coding", "github"):
            if self._TRANSITION_TO_CHAT.match(t):
                return True
            # Simple greetings also unlock
            heuristic = self._rule_keyword(text)
            if heuristic == "chat":
                return True
        return False

    def _update_tracking(self, intent: str) -> None:
        if intent == "chat":
            self._consecutive_chat += 1
        else:
            self._consecutive_chat = 0
        self._last_intent = intent

    def _llm_route(self, user_input: str) -> RouterResult:
        """Call the host LLM as last-resort routing."""
        if self._llm is None:
            return self._build_result("tool", "no router llm available")
        
        try:
            response = self._llm.chat(
                messages=[
                    {"role": "system", "content": ROUTER_PROMPT},
                    {"role": "user", "content": user_input},
                ],
                temperature=0,
                max_tokens=150,
            )
            content = response.get("content", "").strip()
            
            # Extract JSON
            if "{" in content:
                json_str = content[content.index("{"):]
                if "}" in json_str:
                    json_str = json_str[:json_str.rindex("}") + 1]
                    data = json.loads(json_str)
                    intent = data.get("intent", "tool")
                    reason = data.get("reason", "llm classification")
                    # Parse optional policy from LLM
                    policy_data = data.get("policy", {})
                    if policy_data:
                        p = RouterPolicy(
                            memory=policy_data.get("memory", "light"),
                            tools=policy_data.get("tools", "filtered"),
                            history=policy_data.get("history", 6),
                            budget=policy_data.get("budget", 8000),
                        )
                        return RouterResult(intent=intent, reason=reason, policy=p)
                    return self._build_result(intent, reason)
            
            return self._build_result("tool", f"parse fail: {content[:50]}")
            
        except Exception as e:
            logger.warning("Intent router LLM call failed: %s", e)
            return self._build_result("tool", f"router error: {e}")

    def should_compact(self) -> bool:
        return self._consecutive_chat >= 3

    @property
    def is_locked(self) -> bool:
        return self._locked_intent is not None

    @property
    def locked_intent(self) -> Optional[str]:
        return self._locked_intent

    def force_unlock(self) -> None:
        self._locked_intent = None
        self._lock_turns = 0
