"""
Runtime Metrics Store — persistent metrics with Auto Tuning feedback.

Records every request to SQLite. The get_tuning() method reads historical
data to recommend optimized policy values (budget, lock turns, etc.).
"""

from __future__ import annotations
import sqlite3, json, time, logging, threading, os
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
    intent TEXT, confidence REAL, complexity REAL,
    policy_budget INTEGER, policy_history INTEGER,
    policy_memory TEXT, policy_tools TEXT,
    compiler_before INTEGER, compiler_after INTEGER,
    token_saved INTEGER, tool_calls INTEGER, retries INTEGER DEFAULT 0,
    locked INTEGER DEFAULT 0, lock_turns INTEGER DEFAULT 0,
    score REAL, reason TEXT
);
CREATE TABLE IF NOT EXISTS tool_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, request_id INTEGER,
    tool_name TEXT, predicted INTEGER DEFAULT 0, actual INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS intent_stats (
    intent TEXT PRIMARY KEY, total_requests INTEGER DEFAULT 0,
    avg_tokens_before REAL DEFAULT 0, avg_tokens_after REAL DEFAULT 0,
    avg_tool_calls REAL DEFAULT 0, total_saved INTEGER DEFAULT 0,
    hit_count INTEGER DEFAULT 0
);
"""

class MetricsStore:
    _instance = None; _lock = threading.Lock()

    def __new__(cls, db_path=None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path=None):
        if self._initialized: return
        self._initialized = True
        if db_path is None:
            db_path = str(Path.home() / ".hermes" / "runtime_metrics.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._db_path = db_path
        self._local = threading.local()
        self._init_db()
        logger.info("metrics store: %s", db_path)

    def _get_conn(self):
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        return self._local.conn

    def _init_db(self):
        self._get_conn().executescript(SCHEMA); self._get_conn().commit()

    def record_request(self, **kwargs) -> int:
        conn = self._get_conn()
        conn.execute("""INSERT INTO requests (timestamp,intent,confidence,complexity,
            policy_budget,policy_history,policy_memory,policy_tools,
            compiler_before,compiler_after,token_saved,tool_calls,
            retries,locked,lock_turns,score,reason)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (time.time(), kwargs.get("intent"), kwargs.get("confidence",0),
             kwargs.get("complexity",0), kwargs.get("policy_budget",0),
             kwargs.get("policy_history",0), kwargs.get("policy_memory",""),
             kwargs.get("policy_tools",""), kwargs.get("compiler_before",0),
             kwargs.get("compiler_after",0), kwargs.get("token_saved",0),
             kwargs.get("tool_calls",0), kwargs.get("retries",0),
             1 if kwargs.get("locked") else 0, kwargs.get("lock_turns",0),
             kwargs.get("score",0), kwargs.get("reason","")))
        conn.commit()
        rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        intent = kwargs.get("intent","unknown")
        conn.execute("""INSERT INTO intent_stats (intent,total_requests,
            avg_tokens_before,avg_tokens_after,avg_tool_calls,total_saved,hit_count)
            VALUES (?,1,?,?,?,?,1) ON CONFLICT(intent) DO UPDATE SET
            total_requests=total_requests+1,
            avg_tokens_before=(avg_tokens_before*(total_requests-1)+?)/total_requests,
            avg_tokens_after=(avg_tokens_after*(total_requests-1)+?)/total_requests,
            avg_tool_calls=(avg_tool_calls*(total_requests-1)+?)/total_requests,
            total_saved=total_saved+?, hit_count=hit_count+1""",
            (intent, kwargs.get("compiler_before",0), kwargs.get("compiler_after",0),
             kwargs.get("tool_calls",0), kwargs.get("token_saved",0),
             kwargs.get("compiler_before",0), kwargs.get("compiler_after",0),
             kwargs.get("tool_calls",0), kwargs.get("token_saved",0)))
        conn.commit()
        return rid

    def record_tool_prediction(self, request_id, tool, predicted, actual):
        conn = self._get_conn()
        conn.execute("INSERT INTO tool_predictions VALUES (?,?,?,?,?)",
            (None, request_id, tool, 1 if predicted else 0, 1 if actual else 0))
        conn.commit()

    def get_tuning(self, window: int = 500) -> dict:
        """Read historical metrics and return tuned policy values.
        
        Returns:
            {intent: {budget, history, memory, tools, lock_turns, confidence}}
        """
        conn = self._get_conn()
        total = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        if total < 50:
            return {}  # Not enough data
        
        tuning = {}
        intents = conn.execute(
            "SELECT DISTINCT intent FROM requests WHERE intent IS NOT NULL"
        ).fetchall()
        
        for (intent,) in intents:
            if not intent: continue
            rows = conn.execute(
                """SELECT AVG(policy_budget), AVG(compiler_before), AVG(compiler_after),
                   AVG(confidence), AVG(complexity), AVG(tool_calls),
                   AVG(locked), AVG(score),
                   COUNT(*) as cnt
                FROM (SELECT * FROM requests WHERE intent=? ORDER BY id DESC LIMIT ?)
                """, (intent, window)
            ).fetchone()
            if not rows or not rows[-1] or rows[-1] < 10:
                continue
            
            avg_budget, avg_before, avg_after, avg_conf, avg_complex, avg_tools = rows[:6]
            avg_locked, avg_score, cnt = rows[6], rows[7], rows[8]
            
            # Compute tuned budget: historical avg minus margin
            tuned_budget = int(avg_budget * 0.9) if avg_budget else 8000
            tuned_budget = max(800, min(tuned_budget, 20000))
            
            # Tuned history: based on avg complexity
            if avg_complex < 0.15: tuned_history = 4
            elif avg_complex < 0.4: tuned_history = 6
            else: tuned_history = 8
            
            # Tuned lock_turns: longer if high confidence
            tuned_lock = 18 if avg_conf and avg_conf > 0.9 else 15
            
            tuning[intent] = {
                "budget": tuned_budget,
                "history": tuned_history,
                "lock_turns": tuned_lock,
                "avg_confidence": round(avg_conf, 3) if avg_conf else 0,
                "avg_complexity": round(avg_complex, 3) if avg_complex else 0,
                "samples": int(cnt),
                "avg_tools": round(avg_tools, 1) if avg_tools else 0,
            }
        
        return tuning

    def rule_hit_rates(self) -> dict:
        """Return hit rates per router decision source."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT reason, COUNT(*) FROM requests WHERE reason IS NOT NULL GROUP BY reason"
        ).fetchall()
        total = sum(r[1] for r in rows)
        return {r[0]: {"count": r[1], "pct": round(r[1]/total*100, 1)} for r in rows}

    def summary(self, n: int = 10) -> str:
        conn = self._get_conn()
        total = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        L = ["=== Runtime Metrics ===", "Total requests: %d" % total]
        if total == 0: return "\n".join(L)
        avg = conn.execute("SELECT AVG(token_saved),AVG(compiler_before),AVG(compiler_after) FROM requests").fetchone()
        if avg and avg[0]:
            L.append("Avg saved: %d tok (before: %d, after: %d)" % (int(avg[0]),int(avg[1]),int(avg[2])))
        L.append(""); L.append("Intent breakdown:")
        for row in conn.execute("SELECT intent,total_requests,avg_tokens_before,avg_tokens_after,total_saved FROM intent_stats ORDER BY total_requests DESC LIMIT %d"%n).fetchall():
            L.append("  %-12s %4d req  before %5d  after %5d  saved %5d" % row)
        tc = conn.execute("SELECT COUNT(*) FROM tool_predictions").fetchone()[0]
        if tc > 0:
            pred = conn.execute("SELECT COUNT(*) FROM tool_predictions WHERE predicted=1").fetchone()[0]
            act = conn.execute("SELECT COUNT(*) FROM tool_predictions WHERE actual=1").fetchone()[0]
            L.append(""); L.append("Tool predictions: %d pred, %d actual (acc: %.0f%%)" % (pred, act, act/max(1,pred)*100))
        return "\n".join(L)
