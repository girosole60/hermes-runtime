"""
Runtime Health Score — single score (0-100) for overall runtime quality.

Components:
  - Prompt Efficiency (0-25): how tight the prompt is vs baseline
  - Router Accuracy (0-25): how often Router matches expected intent
  - Prediction Accuracy (0-20): how often predicted tools are actually called
  - Lock Efficiency (0-15): how effectively mode lock reduces re-classifications
  - Retry Rate (0-15): how often LLM retries due to wrong tool calls
"""

from __future__ import annotations
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class HealthScore:
    """Computes and tracks runtime health over time."""
    
    def __init__(self):
        self._history: list[dict] = []
    
    def compute(self, metrics: dict) -> dict:
        """Compute health score from current metrics.
        
        Expected metrics keys: prompt_before, prompt_after, router_accuracy,
        prediction_accuracy, lock_hit_rate, retry_rate, intent_confidence.
        """
        score = 0.0
        breakdown = {}
        
        # 1. Prompt Efficiency (0-25)
        before = metrics.get("prompt_before", 16000)
        after = metrics.get("prompt_after", 8000)
        ratio = after / max(1, before)
        # ratio=1.0 → 0pts, ratio=0.3 → 25pts
        prompt_score = max(0, min(25, (1.0 - ratio) / 0.7 * 25))
        score += prompt_score
        breakdown["prompt"] = round(prompt_score, 1)
        
        # 2. Router Accuracy (0-25)
        acc = metrics.get("router_accuracy", 0.8)
        router_score = min(25, acc / 1.0 * 25)
        score += router_score
        breakdown["router"] = round(router_score, 1)
        
        # 3. Prediction Accuracy (0-20)
        pred_acc = metrics.get("prediction_accuracy", 0.5)
        pred_score = min(20, pred_acc / 1.0 * 20)
        score += pred_score
        breakdown["prediction"] = round(pred_score, 1)
        
        # 4. Lock Efficiency (0-15)
        lock_rate = metrics.get("lock_hit_rate", 0.5)
        lock_score = min(15, lock_rate / 1.0 * 15)
        score += lock_score
        breakdown["lock"] = round(lock_score, 1)
        
        # 5. Retry Rate (0-15, inverse)
        retry = metrics.get("retry_rate", 0.1)
        retry_score = max(0, 15 - retry / 0.3 * 15)
        score += retry_score
        breakdown["retry"] = round(retry_score, 1)
        
        result = {
            "total": round(score, 1),
            "max": 100,
            "breakdown": breakdown,
            "grade": self._grade(score),
        }
        self._history.append(result)
        return result
    
    def _grade(self, score: float) -> str:
        if score >= 90: return "A"
        if score >= 80: return "B"
        if score >= 70: return "C"
        if score >= 60: return "D"
        return "F"
    
    def last(self) -> Optional[dict]:
        return self._history[-1] if self._history else None
    
    def trend(self, n: int = 10) -> str:
        recent = self._history[-n:]
        if not recent: return "No data"
        avg = sum(r["total"] for r in recent) / len(recent)
        if len(recent) >= 2:
            delta = recent[-1]["total"] - recent[0]["total"]
            direction = "↑" if delta > 1 else ("↓" if delta < -1 else "→")
        else:
            direction = "→"
        return "Health: %.1f/100 %s (last %d)" % (avg, direction, len(recent))
    
    def summary(self) -> str:
        last = self.last()
        if not last: return "No health data."
        b = last["breakdown"]
        L = ["=== Runtime Health: %.1f/100 (%s) ===" % (last["total"], last["grade"])]
        L.append("  Prompt      %5.1f/25" % b.get("prompt", 0))
        L.append("  Router      %5.1f/25" % b.get("router", 0))
        L.append("  Prediction  %5.1f/20" % b.get("prediction", 0))
        L.append("  Lock        %5.1f/15" % b.get("lock", 0))
        L.append("  Retry       %5.1f/15" % b.get("retry", 0))
        return "\n".join(L)
