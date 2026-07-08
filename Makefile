# discharge-tri-reconcile · Makefile
#
# 一键端到端验证 + 测试 + 审计 + benchmark
# 用法: make demo / make test / make audit-keywords / make replay-test / make bench / make clean
#
# 默认目标: help

SHELL := /usr/bin/env bash
ROOT  := $(shell pwd)
PY    := python
PYTEST := $(PY) -m pytest

# 离线优先(避免外部 LLM 阻塞 demo/CI)
export OFFLINE_MODE ?= true
export MODEL_NAME   ?= claude-sonnet-4-6

SAMPLES_DIR := samples
REPORTS_DIR := reports
DEMO_DIR    := $(REPORTS_DIR)/demo_case_001
BENCH_OUT   := $(REPORTS_DIR)/benchmark.json

.DEFAULT_GOAL := help

.PHONY: help demo test audit-keywords replay-test bench clean

help: ## 显示所有可用目标
	@echo "discharge-tri-reconcile · 可用目标"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	    awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------------------
# demo: 一键跑端到端 demo.sh
# ---------------------------------------------------------------------------
demo: ## 跑 demo.sh 端到端验证(diff.json + 申诉 docx + 差异 PDF + audit.log)
	@bash demo.sh

# ---------------------------------------------------------------------------
# test: pytest + 覆盖率 ≥80%
# ---------------------------------------------------------------------------
test: ## 跑 pytest 全套,断言覆盖率 ≥80%
	@$(PYTEST) --cov=discharge_tri_reconcile --cov-report=term-missing -q

# ---------------------------------------------------------------------------
# audit-keywords: 申诉 docx 敏感词审计,期望命中数 == 0
# ---------------------------------------------------------------------------
audit-keywords: ## 审计 demo 申诉 docx 敏感词,断言命中数 == 0
	@if [ ! -s "$(DEMO_DIR)/complaint.docx" ]; then \
	    echo ">>> $(DEMO_DIR)/complaint.docx 缺失,先跑 make demo"; \
	    exit 2; \
	fi
	@$(PY) -m discharge_tri_reconcile.cli.reconcile_cmd audit-keywords \
	    "$(DEMO_DIR)/complaint.docx"
	@HIT=$$( $(PY) -m discharge_tri_reconcile.cli.reconcile_cmd audit-keywords \
	    "$(DEMO_DIR)/complaint.docx" 2>&1 | grep -oE 'hits=[0-9]+' | head -1 | cut -d= -f2); \
	if [ "$$HIT" != "0" ]; then \
	    echo "FAIL: 申诉 docx 命中 $$HIT 个敏感词(期望 0)" >&2; \
	    exit 1; \
	fi
	@echo "OK: 申诉 docx 关键词审计命中数 == 0"

# ---------------------------------------------------------------------------
# replay-test: 字段级重放一致性 ≥99.5%(≥1000 抽样)
# ---------------------------------------------------------------------------
replay-test: ## 跑字段级抽样 ≥1000,断言一致率 ≥99.5%
	@$(PY) -m pytest tests/integration/test_replay_consistency.py -v

# ---------------------------------------------------------------------------
# bench: 跑 benchmark 输出 reports/benchmark.json
# ---------------------------------------------------------------------------
bench: ## 跑 baseline vs 字段级 benchmark,断言 delta_f1 ≥ 0.2
	@$(PY) -c "from pathlib import Path; \
from discharge_tri_reconcile.reconcile.baseline_compare import run_benchmark; \
run_benchmark( \
    csv_path=Path('$(SAMPLES_DIR)/benchmark_synth.csv'), \
    output_path=Path('$(BENCH_OUT)'), \
    gt_dict=None, \
)"
	@$(PY) -c "import json; \
b = json.load(open('$(BENCH_OUT)')); \
print(f\"naive_f1={b['benchmark']['naive']['f1']:.4f} \" \
      f\"field_level_f1={b['benchmark']['field_level']['f1']:.4f} \" \
      f\"delta_f1={b['benchmark']['delta_f1']:.4f} \" \
      f\"hard_pass={b['benchmark']['hard_pass']}\"); \
import sys; \
sys.exit(0 if b['benchmark']['hard_pass'] else 1)"

# ---------------------------------------------------------------------------
# clean: 清理运行时数据 + 缓存
# ---------------------------------------------------------------------------
clean: ## 清理 reports / 缓存 / 构建产物(score.json 由 round 元数据管,保留)
	@rm -rf $(REPORTS_DIR)/*/audit.log $(REPORTS_DIR)/*/complaint.docx \
	       $(REPORTS_DIR)/*/reconcile_report.pdf $(REPORTS_DIR)/*/diff.json
	@find . -type d \( -name "__pycache__" -o -name ".pytest_cache" \
	    -o -name ".mypy_cache" -o -name ".ruff_cache" -o -name ".cache" \) \
	    -exec rm -rf {} + 2>/dev/null || true
	@find . -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.log" \
	    -o -name "*.tmp" -o -name "*.temp" \) -delete 2>/dev/null || true
	@echo "OK: 清理完成"