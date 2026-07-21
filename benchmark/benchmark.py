"""Benchmark — runs test queries through the Runtime plugin and reports metrics."""

from __future__ import annotations
import sys, os, json, time
from dataclasses import dataclass, field

PLUGIN_DIR = os.path.expanduser("~/.hermes/plugins/context-router")
HERMES_SRC = os.path.expanduser("~/.hermes/hermes-agent")
PROJECT_DIR = os.path.expanduser("~/Desktop/hermes-runtime")
for p in (HERMES_SRC, PLUGIN_DIR, PROJECT_DIR):
    if p not in sys.path: sys.path.insert(0, p)

TEST_SETS = {
    "chat": [
        ("你好","chat"),("hi","chat"),("早","chat"),("好的","chat"),
        ("继续","chat"),("嗯","chat"),("谢谢","chat"),("走了","chat"),
        ("拜拜","chat"),("可以","chat"),("行","chat"),("没事了","chat"),
        ("聊聊","chat"),("hello","chat"),("辛苦了","chat"),("多谢","chat"),
        ("再见","chat"),("Ok","chat"),("好的谢谢","chat"),("继续吧","chat"),
    ],
    "coding": [
        ("写个Python脚本计算斐波那契","coding"),("帮我看看这个bug","coding"),
        ("重构一下这个函数","coding"),("优化这段代码","coding"),
        ("写个测试用例","coding"),("编译这个项目","coding"),
        ("帮我debug","coding"),("实现一个二分查找","coding"),
        ("修复这个编译错误","coding"),("添加新功能","coding"),
        ("重构这个模块","coding"),("优化查询性能","coding"),
        ("写个装饰器","coding"),("实现工厂模式","coding"),
        ("修复内存泄漏","coding"),("写个单元测试","coding"),
        ("实现API接口","coding"),("优化数据库查询","coding"),
        ("重构这个类","coding"),("修复并发问题","coding"),
    ],
    "github": [
        ("帮我看看这个PR","github"),("review一下这个pull request","github"),
        ("看看有没有新的issue","github"),("合并这个PR","github"),
        ("创建一个issue","github"),("看看CI为什么挂了","github"),
        ("提交代码","github"),("看看最近的commit","github"),
        ("处理这个merge冲突","github"),("创建一个新分支","github"),
        ("review代码变更","github"),("看看workflow状态","github"),
        ("关闭这个issue","github"),("指派reviewer","github"),
        ("看看PR的改动","github"),("提交review意见","github"),
        ("rebase这个分支","github"),("看看提交历史","github"),
        ("发布新版本","github"),("打tag","github"),
    ],
    "trading": [
        ("ETH现在多少钱","trading"),("看看我的持仓","trading"),
        ("BTC价格多少","trading"),("帮我买入100U","trading"),
        ("设置网格策略","trading"),("看看收益","trading"),
        ("查询订单历史","trading"),("更新止盈止损","trading"),
        ("看看市场行情","trading"),("分析交易对","trading"),
        ("计算收益率","trading"),("查看资金费率","trading"),
        ("调整杠杆","trading"),("查询K线数据","trading"),
        ("查看深度图","trading"),("设置价格提醒","trading"),
        ("查看账户余额","trading"),("查询成交记录","trading"),
        ("分析亏损原因","trading"),("回测策略","trading"),
    ],
    "search": [
        ("搜索AI最新新闻","search"),("查一下今天的天气","search"),
        ("搜索Python教程","search"),("找一下这个文档","search"),
        ("查查最新的科技趋势","search"),("搜索一下这个项目","search"),
        ("查一下最近的比赛结果","search"),("找一下相关论文","search"),
        ("查查这是什么意思","search"),("搜索开源替代品","search"),
        ("查一下这个API用法","search"),("找找最佳实践","search"),
        ("搜索这个问题的解决方案","search"),("查一下历史数据","search"),
        ("找相关资料","search"),("搜索这个关键词","search"),
        ("查一下最新的版本","search"),("找找对比分析","search"),
        ("查一查配置文档","search"),("搜索这个错误信息","search"),
    ],
    "multi": [
        ("帮我看看PR然后总结再发Slack","tool"),
        ("查一下ETH价格然后更新网格","trading"),
        ("编译项目然后运行测试","coding"),
        ("搜索解决方案然后修改代码","coding"),
        ("看看最近的commit然后创建issue","github"),
        ("分析数据然后画图","coding"),
        ("搜索论文然后总结","search"),
        ("查持仓然后调仓再发报告","trading"),
        ("看issue然后修bug再提交PR","github"),
        ("搜索错误然后修复再提交","coding"),
    ],
}

@dataclass
class BenchmarkResult:
    query: str = ""; expected_intent: str = ""; actual_intent: str = ""
    match: bool = False; confidence: float = 0.0; complexity: float = 0.0
    policy_budget: int = 0; policy_history: int = 0
    policy_memory: str = ""; policy_tools: str = ""
    policy_score: float = 0.0; locked: bool = False; router_source: str = ""

def run_benchmark():
    from runtime_core.router.intent import IntentRouter
    from runtime_core.router.complexity import ComplexityEstimator
    from runtime_core.router.adaptive import AdaptivePolicyEngine
    results = {}; all_r = []
    for sname, queries in TEST_SETS.items():
        sr = []; router = IntentRouter(); adaptive = AdaptivePolicyEngine()
        for q, exp in queries:
            br = BenchmarkResult(query=q, expected_intent=exp)
            res = router.classify(q)
            cpx = ComplexityEstimator.estimate(q, adaptive.conversation.total_turns)
            adaptive.record_intent(res.intent)
            pol = adaptive.compute(intent=res.intent, complexity=cpx, confidence=res.confidence)
            br.actual_intent = res.intent; br.match = res.intent == exp
            br.confidence = res.confidence; br.complexity = cpx
            br.policy_budget = pol.get("budget", 0); br.policy_history = pol.get("history", 0)
            br.policy_memory = pol.get("memory", ""); br.policy_tools = pol.get("tools", "")
            br.policy_score = pol.get("_score", 0); br.locked = router.is_locked
            br.router_source = res.reason; sr.append(br); all_r.append(br)
        results[sname] = sr
    return {"by_set": results, "all": all_r}

def format_report(data):
    ar = data["all"]; bs = data["by_set"]
    t = len(ar); m = sum(1 for r in ar if r.match)
    L = ["="*60,"  Hermes Runtime Benchmark Report","="*60,""]
    L.append("  Overall: %d/%d matched (%.1f%%)" % (m, t, m/t*100 if t else 0))
    L.append(""); L.append("  %-12s %5s %5s %5s %5s %7s %5s" % ("Set","Total","Match","Rate%","Conf","Budget","Score"))
    L.append("  "+"-"*54)
    for sn, sr in bs.items():
        n=len(sr); mt=sum(1 for r in sr if r.match)
        L.append("  %-12s %5d %5d %5.0f%% %5.0f%% %7d %5.3f" % (
            sn,n,mt,mt/n*100,sum(r.confidence for r in sr)/n*100,
            int(sum(r.policy_budget for r in sr)/n),
            sum(r.policy_score for r in sr)/n))
    L.append(""); avg_b = sum(r.policy_budget for r in ar)/t
    L.append("  Averages: Conf=%.1f%% Complex=%.3f Budget=%d Score=%.3f" % (
        sum(r.confidence for r in ar)/t*100, sum(r.complexity for r in ar)/t,
        int(avg_b), sum(r.policy_score for r in ar)/t))
    L.append("  Savings: %.1f%% (baseline 16000, runtime %d)" % (
        (16000-avg_b)/160*100, int(avg_b)))
    errs = [r for r in ar if not r.match]
    if errs:
        L.append(""); L.append("  Mismatches (%d, first 10):" % len(errs))
        for r in errs[:10]:
            L.append("    exp=%-10s got=%-10s conf=%.2f src=%-10s q=%s" % (
                r.expected_intent, r.actual_intent, r.confidence, r.router_source, r.query[:25]))
    L.append(""); L.append("="*60)
    return "\n".join(L)

def export_json(data, path):
    import json
    results = [{"query":r.query,"expected":r.expected_intent,"actual":r.actual_intent,
        "match":r.match,"confidence":r.confidence,"complexity":r.complexity,
        "budget":r.policy_budget} for r in data["all"]]
    with open(path,"w") as f: json.dump(results, f, ensure_ascii=False, indent=2)
    return path

if __name__ == "__main__":
    d = run_benchmark(); print(format_report(d))
    j = export_json(d, "/tmp/hermes-runtime-benchmark.json")
    print("\nJSON: %s" % j)
