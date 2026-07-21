"""
Adaptive Policy Engine — score-based, with tool prediction learning and lock TTL.

Instead of if/else thresholds, computes a continuous budget score:

    BudgetScore = f(complexity, confidence, conversation, compiler_feedback, memory_need, tool_need)

Each factor contributes a weight. The final score maps to a smooth budget.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time
import logging
import math

logger = logging.getLogger(__name__)


@dataclass
class CompilerFeedback:
    """Feedback from the Compiler after a compile cycle."""
    system_tokens: int = 0
    history_tokens: int = 0
    memory_tokens: int = 0
    skills_tokens: int = 0
    tools_tokens: int = 0
    total_tokens: int = 0
    budget: int = 8000
    over_budget: bool = False
    trimmed_components: list[str] = None
    predicted_tools: list[str] = None
    actual_called_tools: list[str] = None
    tool_calls_count: int = 0
    unused_skills: int = 0

    def __post_init__(self):
        if self.trimmed_components is None:
            self.trimmed_components = []
        if self.predicted_tools is None:
            self.predicted_tools = []
        if self.actual_called_tools is None:
            self.actual_called_tools = []


@dataclass
class ConversationState:
    """Recent conversation history for adaptive routing."""
    recent_intents: list[str] = None
    total_turns: int = 0
    last_turn_time: float = 0.0
    lock_start_time: float = 0.0
    lock_start_turn: int = 0

    def __post_init__(self):
        if self.recent_intents is None:
            self.recent_intents = []
        self.last_turn_time = time.time()
    
    def dominant_intent(self, window: int = 10) -> Optional[str]:
        recent = self.recent_intents[-window:]
        if not recent:
            return None
        counts: dict[str, int] = {}
        for i in recent:
            counts[i] = counts.get(i, 0) + 1
        best = max(counts, key=counts.get)
        if counts[best] > len(recent) * 0.6:
            return best
        return None
    
    def lock_ttl_expired(self, max_turns: int = 15, max_minutes: int = 20) -> bool:
        """Check if conversation lock should expire."""
        if self.lock_start_turn == 0:
            return False
        # Turn-based TTL
        if (self.total_turns - self.lock_start_turn) >= max_turns:
            return True
        # Time-based TTL
        if self.lock_start_time > 0 and (time.time() - self.lock_start_time) > max_minutes * 60:
            return True
        return False


class ToolPredictor:
    """Learns which tools are actually called vs predicted. Decays unused tool weights."""
    
    def __init__(self, decay: float = 0.05):
        self._tool_weights: dict[str, float] = {}
        self._tool_calls: dict[str, int] = {"predicted": 0, "actual": 0}
        self._decay = decay
    
    def record(self, predicted: list[str], actual: list[str]):
        """Record a prediction vs actual call cycle. Decay unused tool weights."""
        self._tool_calls["predicted"] += len(predicted)
        self._tool_calls["actual"] += len(actual)
        
        for tool in predicted:
            if tool not in self._tool_weights:
                self._tool_weights[tool] = 1.0
            if tool in actual:
                self._tool_weights[tool] = min(1.0, self._tool_weights[tool] + self._decay)
            else:
                self._tool_weights[tool] = max(0.1, self._tool_weights[tool] - self._decay)
    
    def weight(self, tool: str) -> float:
        """Return weight for a tool (0.1-1.0). Lower = less likely to be needed."""
        return self._tool_weights.get(tool, 1.0)
    
    def predicted_count(self) -> int:
        return self._tool_calls.get("predicted", 0)
    
    def actual_count(self) -> int:
        return self._tool_calls.get("actual", 0)
    
    def accuracy(self) -> float:
        if self._tool_calls["predicted"] == 0:
            return 1.0
        # Ratio of actual tool calls to predicted tools
        return self._tool_calls["actual"] / max(1, self._tool_calls["predicted"])


class AdaptivePolicyEngine:
    """Score-based policy engine with tool learning and lock TTL."""
    
    # Budget scale: min=800, nominal=8000, max=20000
    BUDGET_MIN = 800
    BUDGET_BASE = 8000
    BUDGET_MAX = 20000
    HISTORY_MIN = 0
    HISTORY_MAX = 20
    
    def __init__(self):
        self.conversation = ConversationState()
        self._last_feedback: Optional[CompilerFeedback] = None
        self._tool_predictor = ToolPredictor()
    
    def record_intent(self, intent: str):
        self.conversation.recent_intents.append(intent)
        self.conversation.total_turns += 1
        self.conversation.last_turn_time = time.time()
        if len(self.conversation.recent_intents) > 50:
            self.conversation.recent_intents.pop(0)
    
    def record_lock(self):
        """Called when mode lock is activated."""
        self.conversation.lock_start_time = time.time()
        self.conversation.lock_start_turn = self.conversation.total_turns
    
    def lock_expired(self) -> bool:
        return self.conversation.lock_ttl_expired()
    
    def record_compiler_feedback(self, feedback: CompilerFeedback):
        self._last_feedback = feedback
        # Feed tool prediction data
        if feedback.predicted_tools or feedback.actual_called_tools:
            self._tool_predictor.record(
                feedback.predicted_tools or [],
                feedback.actual_called_tools or [],
            )
    
    @property
    def last_compiler_feedback(self) -> Optional[CompilerFeedback]:
        return self._last_feedback

    def set_tuning(self, tuning: dict):
        """Load tuned policy values from MetricsStore (Auto Tuning).
        
        tuning format: {intent: {budget, history, lock_turns}}
        Called once at startup.
        """
        self._tuning = tuning
        if tuning:
            logger.info("adaptive: loaded tuning for %d intents", len(tuning))
    
    def _intent_stability(self, intent: str, window: int = 10) -> float:
        """Compute intent stability: how consistently the user stays in this intent.
        
        Returns 0.0 (chaotic) → 1.0 (very stable).
        """
        recent = self.conversation.recent_intents[-window:]
        if not recent: return 0.5
        match = sum(1 for i in recent if i == intent)
        return match / len(recent)
    
    def compute(
        self,
        intent: str,
        complexity: float = 0.0,
        confidence: float = 1.0,
        base_policy: Optional[dict] = None,
        lock_turns: int = 0,
        lock_active: bool = False,
    ) -> dict:
        """Compute final policy using continuous scoring, not if/else thresholds."""
        from router.complexity import ComplexityEstimator
        
        # ── Compound Confidence ──
        final_confidence = confidence
        if lock_active and lock_turns > 3:
            final_confidence = min(1.0, final_confidence + 0.05 * min(lock_turns / 10, 1.0))
        dominant = self.conversation.dominant_intent()
        if dominant and dominant == intent and self.conversation.total_turns > 5:
            recent = self.conversation.recent_intents[-min(20, len(self.conversation.recent_intents)):]
            match_ratio = sum(1 for i in recent if i == intent) / len(recent) if recent else 0
            if match_ratio > 0.7:
                final_confidence = min(1.0, final_confidence + 0.08 * match_ratio)
        
        # ── Score-based Budget ──
        # ── Score-based Budget ──
        score = 0.0
        
        # Factor 1: Complexity (0-0.4)
        score += complexity * 0.4
        
        # Factor 2: Inverse confidence (low confidence = more budget headroom)
        score += (1.0 - final_confidence) * 0.15
        
        # Factor 3: Tool prediction accuracy (unreliable tools = keep more context)
        tool_acc = self._tool_predictor.accuracy()
        if tool_acc < 0.5:
            score += 0.1
        
        # Factor 4: Recent over-budget penalty
        if self._last_feedback and self._last_feedback.over_budget:
            over_pct = (self._last_feedback.total_tokens - self._last_feedback.budget) / max(1, self._last_feedback.budget)
            score += min(over_pct, 0.5) * 0.1
        
        # Factor 5: Intent Stability (stable → less budget needed)
        stability = self._intent_stability(intent)
        score -= stability * 0.1  # Subtract: stable = tighter budget
        score = max(0.0, score)
        
        # ── Apply Auto-Tuned values ──
        base_budget = self.BUDGET_BASE
        base_history = 6
        if hasattr(self, '_tuning') and self._tuning and intent in self._tuning:
            tuned = self._tuning[intent]
            base_budget = tuned.get("budget", base_budget)
            base_history = tuned.get("history", base_history)
        
        # Budget: smooth mapping from score, with auto-tuned base
        if score < 0.3:
            budget = int(self.BUDGET_MIN + (score / 0.3) * (base_budget - self.BUDGET_MIN))
        else:
            t = (score - 0.3) / 0.7
            budget = int(base_budget + t * (self.BUDGET_MAX - base_budget))
        
        # ── Score-based History ──
        # score 0.0 → 2 turns, score 0.5 → 6 turns, score 1.0 → 15 turns
        history = int(self.HISTORY_MIN + score * (self.HISTORY_MAX - self.HISTORY_MIN))
        history = max(self.HISTORY_MIN, min(history, self.HISTORY_MAX))
        
        # ── Score-based Memory ──
        if score < 0.15:
            memory = "none"
        elif score < 0.4:
            memory = "light"
        else:
            memory = "full"
        
        # ── Score-based Tools ──
        if score < 0.1:
            tools = "none"
        elif score < 0.35:
            tools = "filtered"
        else:
            tools = "all"
        
        # ── Apply intent base as minimum ──
        from router.intent import RouterPolicy
        base = RouterPolicy.for_intent(intent)
        budget = max(base.budget // 2, budget)  # At least half of intent base
        history = max(2 if intent != "chat" else 0, history)
        
        # ── Clamp ──
        budget = max(self.BUDGET_MIN, min(budget, self.BUDGET_MAX))
        
        # ── Multi-pass: if still over budget after tuning, keep tightening ──
        # Pass 2: memory → none if budget still > 12000
        if budget > 12000:
            memory = "none"
        # Pass 3: history → 2 if budget still > 16000  
        if budget > 16000:
            history = max(2, history - 2)
        # Pass 4: tools → filtered if budget still > 18000
        if budget > 18000:
            tools = "filtered"
        
        return {
            "budget": budget,
            "history": history,
            "memory": memory,
            "tools": tools,
            "_confidence": final_confidence,
            "_score": round(score, 3),
        }
    
    def _more_permissive(self, a: str, b: str) -> str:
        order = {"none": 0, "light": 1, "filtered": 2, "full": 3, "all": 4}
        return a if order.get(a, 0) >= order.get(b, 0) else b
    
    def _less_permissive(self, val: str) -> str:
        order = ["all", "full", "filtered", "light", "none"]
        try:
            idx = order.index(val)
            return order[min(idx + 1, len(order) - 1)]
        except ValueError:
            return val
