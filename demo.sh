#!/usr/bin/env bash
# demo.sh · 一键端到端验证
#
# 流程:
#   1) 清理旧 demo 输出
#   2) 跑 samples/case_001(覆盖 4 类已知差异)→ CLI reconcile
#   3) 断言 diff.json / complaint.docx / reconcile_report.pdf / audit.log
#      四件套均存在且非空
#
# 用法:
#   ./demo.sh           # 一键跑通
#   make demo           # 等价
#
# 退出码:
#   0 - 全部断言通过
#   1 - 任一文件缺失 / CLI 退出码非 0 / 数据错误

set -euo pipefail

# 定位项目根
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 离线模式 + 兜底正则抽取(避免依赖外部 LLM)
export OFFLINE_MODE="${OFFLINE_MODE:-true}"
export MODEL_NAME="${MODEL_NAME:-claude-sonnet-4-6}"

# 1) 准备目录
DEMO_DIR="reports/demo_case_001"
rm -rf "$DEMO_DIR"
mkdir -p "$DEMO_DIR"

echo ">>> [1/4] 准备合成样例 + 输出目录: $DEMO_DIR"

# 2) 跑 CLI reconcile
echo ">>> [2/4] 跑 CLI reconcile(覆盖 4 类已知差异)"
EXIT_CODE=0
python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile \
    --pdf "samples/case_001/discharge.pdf" \
    --his-csv "samples/case_001/his.csv" \
    --xml "samples/case_001/medical.xml" \
    --vendor "a" \
    --offline \
    --reports-dir "$DEMO_DIR" || EXIT_CODE=$?

if [ "$EXIT_CODE" -eq 0 ]; then
    echo "    WARN: CLI 退出码 0(无差异),期望 1(case_001 含 4 类差异)"
elif [ "$EXIT_CODE" -eq 1 ]; then
    echo "    OK: CLI 退出码 1(有差异,符合 case_001 预期)"
elif [ "$EXIT_CODE" -eq 2 ]; then
    echo "    FAIL: CLI 退出码 2(数据缺失,期望 1)" >&2
    exit 1
else
    echo "    FAIL: CLI 退出码 $EXIT_CODE(异常)" >&2
    exit 1
fi

# 3) 校验四件套
echo ">>> [3/4] 校验四件套"
EXPECTED_FILES=(
    "diff.json:三方对账差异 JSON 数组"
    "complaint.docx:事实陈述式医保申诉 docx"
    "reconcile_report.pdf:字段级三方对齐 PDF 报告"
    "audit.log:审计日志(JSONL,可重放)"
)
ALL_OK=1
for entry in "${EXPECTED_FILES[@]}"; do
    f="${entry%%:*}"
    desc="${entry#*:}"
    target="$DEMO_DIR/$f"
    if [ ! -s "$target" ]; then
        echo "    FAIL: $f 缺失或为空  ($desc)" >&2
        ALL_OK=0
        continue
    fi
    size=$(wc -c < "$target" | tr -d ' ')
    echo "    OK: $f ($size bytes)  -- $desc"
done

if [ "$ALL_OK" -ne 1 ]; then
    echo ">>> [FAIL] demo.sh 校验失败:有文件缺失"
    exit 1
fi

# 4) 校验 4 类差异都已触发
echo ">>> [4/4] 校验 4 类差异都触发"
# 注:CALIBER_MISMATCH 在 M2-7 起会被拆分为子类(CALIBER_DX / CALIBER_RESCUE /
# CALIBER_ABX);demo 用 get_parent_type() 归一比对父类
DIFF_TYPES_FOUND=$(python -c "
import json, sys
with open('$DEMO_DIR/diff.json', encoding='utf-8') as fh:
    diffs = json.load(fh)
try:
    from discharge_tri_reconcile.reconcile.diff_classifier import get_parent_type
    parents = sorted({get_parent_type(d['diff_type']) for d in diffs})
except ImportError:
    parents = sorted({d['diff_type'] for d in diffs})
print(' '.join(parents))
")
echo "    diff types found (parent): $DIFF_TYPES_FOUND"

MISSING=()
for expected in MISSING CALIBER_MISMATCH CODE_VERSION_MISMATCH RANGE_OVERFLOW; do
    if ! echo "$DIFF_TYPES_FOUND" | grep -q "$expected"; then
        MISSING+=("$expected")
    fi
done
if [ ${#MISSING[@]} -gt 0 ]; then
    echo "    FAIL: 缺失 4 类差异中的: ${MISSING[*]}" >&2
    exit 1
fi
echo "    OK: 4 类差异全数触发(MISSING/CALIBER_MISMATCH/CODE_VERSION_MISMATCH/RANGE_OVERFLOW)"

echo ">>> [DONE] demo.sh 通过 ✓"
echo "    输出目录: $DEMO_DIR"
exit 0