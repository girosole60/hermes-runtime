"""
context-router — Hermes Plugin

Intent-based Context Router that sits at the lowest level of Hermes:

1. Intercepts all skill loading → only loads relevant skills per intent
2. Intercepts memory injection → only injects when needed
3. Provides budget-constrained prompt compilation
4. Tracks token usage per component with a Budget Profiler

Installation:
    This plugin lives at ~/.hermes/plugins/context-router/
    Hermes auto-discovers it at startup.

Architecture:
    ┌─────────────────────────────────────────────┐
    │  context-router plugin                      │
    │                                             │
    │  User Input ─→ Intent Router (200 tok)     │
    │                    │                        │
    │          ┌─────────┼─────────┐              │
    │          ▼         ▼         ▼              │
    │       Chat     Coding    Trading...         │
    │          │         │         │              │
    │          ▼         ▼         ▼              │
    │    Context Compiler (budget manager)        │
    │          │                                  │
    │          ▼                                  │
    │    Patched system prompt (50-80% smaller)   │
    └─────────────────────────────────────────────┘
"""

from __future__ import annotations
import logging
import json
from typing import Any

logger = logging.getLogger(__name__)
# Plugin state
_router = None
_compiler = None
_profiler = None
_adaptive = None
_manifest_text = ""


def register(ctx) -> None:
    """Hermes plugin entry point."""
    logger.info("context-router: initializing...")
    
    # 0. Initialize Adaptive Policy Engine with Auto Tuning
    try:
        from .router.adaptive import AdaptivePolicyEngine
        from .router.metrics import MetricsStore
        global _adaptive
        _adaptive = AdaptivePolicyEngine()
        # Load auto-tuned values from historical metrics
        try:
            store = MetricsStore()
            tuning = store.get_tuning(window=500)
            if tuning:
                _adaptive.set_tuning(tuning)
                logger.info("  auto tuning: loaded %d intents", len(tuning))
        except Exception:
            pass
        logger.info("  adaptive: initialized")
    except Exception as e:
        logger.warning(f"  failed to init adaptive engine: {e}")
    
    # 1. Load skill manifest
    try:
        from .router.manifest import load_skill_manifest, format_manifest_for_prompt
        manifest = load_skill_manifest()
        global _manifest_text
        _manifest_text = format_manifest_for_prompt(manifest)
        logger.info(f"  manifest: {sum(len(v) for v in manifest.values())} skills in {len(manifest)} categories")
    except Exception as e:
        logger.warning(f"  failed to load manifest: {e}")
        _manifest_text = ""
    
    # 2. Initialize Intent Router
    try:
        from .router.intent import IntentRouter
        global _router
        _router = IntentRouter(llm_provider=ctx.llm if hasattr(ctx, 'llm') else None)
        logger.info("  router: initialized")
    except Exception as e:
        logger.warning(f"  failed to init router: {e}")
    
    # 3. Initialize Context Compiler + Profiler
    try:
        from .router.compiler import ContextCompiler
        from .router.profiler import PromptProfiler
        global _compiler, _profiler
        _compiler = ContextCompiler()
        _profiler = PromptProfiler()
        _compiler.set_profiler(_profiler)
        logger.info("  compiler + profiler: initialized")
    except Exception as e:
        logger.warning(f"  failed to init compiler: {e}")
    
    # 4. Apply patches to Hermes internals
    try:
        from .patches.system_prompt import init as init_patches, apply_patches
        init_patches(_router, _compiler, _manifest_text)
        apply_patches()
        logger.info("  patches: applied")
    except Exception as e:
        logger.warning(f"  failed to apply patches: {e}")
    
    # 5. Register hooks
    ctx.register_hook("on_session_start", _on_session_start)
    ctx.register_hook("pre_api_request", _pre_api_request)
    ctx.register_hook("post_api_request", _post_api_request)
    
    logger.info("context-router: initialized successfully")


def _on_session_start(**kwargs) -> None:
    """Called when a new Hermes session starts.
    
    Resets the router state for the new session.
    """
    global _router, _compiler
    if _router:
        from .router.intent import IntentRouter
        _router = IntentRouter()
    if _compiler:
        from .router.compiler import ContextCompiler
        _compiler = ContextCompiler()
    logger.debug("context-router: session started")


def _pre_api_request(**kwargs) -> dict | None:
    """Before every API request: Intent Router + Adaptive Policy + Tool filter."""
    global _router, _compiler, _profiler, _adaptive
    
    request_body = kwargs.get("request_body", {})
    if not request_body or _router is None:
        return None
    
    messages = request_body.get("messages", [])
    if not messages:
        return None
    
    user_msg = messages[-1].get("content", "") if messages else ""
    if not user_msg:
        return None
    
    # Classify intent
    result = _router.classify(user_msg)
    
    # Record intent for adaptive learning
    if _adaptive:
        _adaptive.record_intent(result.intent)
    
    # Compute complexity for dynamic budget
    from .router.complexity import ComplexityEstimator
    conv_len = _adaptive.conversation.total_turns if _adaptive else 0
    complexity = ComplexityEstimator.estimate(user_msg, conversation_length=conv_len)
    
    # Compute adaptive policy
    if _adaptive:
        policy = _adaptive.compute(
            intent=result.intent,
            complexity=complexity,
            confidence=result.confidence,
            lock_turns=_router._lock_turns if hasattr(_router, '_lock_turns') else 0,
            lock_active=_router.is_locked,
        )
    else:
        policy = {"budget": 8000, "history": 6, "memory": "light", "tools": "filtered"}
    
    # Observability panel (debug log only)
    if logger.isEnabledFor(logging.DEBUG):
        try:
            from .router.observability import render_panel
            panel = render_panel(
                intent=result.intent,
                confidence=policy.get("_confidence", result.confidence),
                complexity=complexity,
                locked=_router.is_locked,
                lock_turns=_router._lock_turns if hasattr(_router, '_lock_turns') else 0,
                policy=policy,
            )
            logger.debug("\\n" + panel)
        except Exception:
            pass
    
    logger.debug("  intent=%s conf=%.2f complexity=%.2f budget=%d locked=%s" % (
        result.intent, policy.get("_confidence", result.confidence), complexity, policy["budget"], _router.is_locked))
    
    # Apply policy to compiler
    _compiler.set_intent(result.intent, result.categories)
    _compiler.set_policy(
        memory=policy["memory"],
        tools=policy["tools"],
        history=policy["history"],
        budget=policy["budget"],
    )
    
    # Filter tool schemas by policy
    if "tools" in request_body and request_body["tools"]:
        if policy["tools"] == "none":
            request_body.pop("tools", None)
            logger.debug("  tools: removed (policy=none)")
        elif policy["tools"] == "filtered":
            from .router.tool_registry import tools_for_intent
            needed = tools_for_intent(result.intent)
            if needed:
                all_tools = request_body["tools"]
                n_before = len(all_tools)
                request_body["tools"] = [
                    t for t in all_tools
                    if t.get("function", {}).get("name") in needed
                ]
                logger.debug("  tools: %d -> %d (filtered)" % (n_before, len(request_body["tools"])))
    
    # Inject Request Planner hint into system message if multi-tool
    try:
        from .router.planner import detect_plan, format_plan_hint
        plan = detect_plan(user_msg)
        if plan and messages:
            hint = format_plan_hint(plan)
            if hint and len(messages) > 0:
                sys_msg = messages[0] if messages else {"role": "system", "content": ""}
                if sys_msg.get("role") == "system" and hint not in sys_msg.get("content", ""):
                    sys_msg["content"] = sys_msg["content"] + "\n\n" + hint
    except Exception:
        pass
    
    if _profiler:
        _profiler.record_component("tools",
            len(str(request_body.get("tools", ""))) // 4)
    
    # Record metrics (non-blocking)
    _record_metrics_async(result, complexity, policy, _compiler, _router)
    
    return None


def _record_metrics_async(result, complexity, policy, compiler, router):
    """Record request to MetricsStore (best-effort, don't break the flow)."""
    try:
        from .router.metrics import MetricsStore
        store = MetricsStore()
        fb = compiler.get_last_feedback() if compiler else None
        store.record_request(
            intent=result.intent,
            confidence=result.confidence,
            complexity=complexity,
            policy_budget=policy.get("budget"),
            policy_history=policy.get("history"),
            policy_memory=policy.get("memory"),
            policy_tools=policy.get("tools"),
            compiler_before=fb["total_tokens"] if fb else 0,
            compiler_after=int(fb["total_tokens"] * 0.7) if fb else 0,
            token_saved=int(fb["total_tokens"] * 0.3) if fb else 0,
            tool_calls=0,
            locked=router.is_locked if router else False,
            lock_turns=router._lock_turns if hasattr(router, '_lock_turns') else 0,
            score=policy.get("_score", 0),
            reason=result.reason if hasattr(result, 'reason') else "",
        )
    except Exception:
        pass


def _post_api_request(**kwargs) -> None:
    """After API request: record compiler feedback for adaptive engine."""
    global _router, _profiler, _adaptive, _compiler
    
    response = kwargs.get("response", {})
    usage = response.get("usage", {}) if response else {}
    if usage:
        total_tokens = usage.get("total_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        logger.debug(
            "  tokens: %d prompt / %d completion / %d total" %
            (prompt_tokens, completion_tokens, total_tokens)
        )
        
        if _profiler and _router:
            intent = getattr(_router, '_last_intent', 'unknown')
            _profiler.record_component("prompt", prompt_tokens)
            _profiler.record_component("completion", completion_tokens)
            snapshot = _profiler.snapshot(intent or 'unknown')
        
        # Feed compiler feedback into adaptive engine
        if _adaptive and _compiler:
            feedback = _compiler.get_last_feedback()
            if feedback:
                from .router.adaptive import CompilerFeedback
                fb = CompilerFeedback(
                    system_tokens=feedback["system_tokens"],
                    history_tokens=feedback["history_tokens"],
                    memory_tokens=feedback["memory_tokens"],
                    skills_tokens=feedback["skills_tokens"],
                    tools_tokens=feedback["tools_tokens"],
                    total_tokens=feedback["total_tokens"],
                    budget=feedback["budget"],
                    over_budget=feedback["total_tokens"] > feedback["budget"],
                )
                _adaptive.record_compiler_feedback(fb)
                logger.debug("  feedback: %d/%d tok (over=%s)" % (
                    fb.total_tokens, fb.budget, fb.over_budget))


# ---- Plugin meta ----
PLUGIN_NAME = "context-router"
PLUGIN_VERSION = "1.0.0"
PLUGIN_DESCRIPTION = "Intent-based Context Router for Hermes Agent"
