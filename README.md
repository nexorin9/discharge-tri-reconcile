# discharge-tri-reconcile（出院三方对账 · 事实陈述式医保申诉草稿生成器）

面向三甲医院**医保办对账员**的 CLI 工具：**自动对齐出院小结 PDF / HIS 结算 CSV / 医保平台回传 XML 三方字段**，输出**字段级三方语义对齐表 + 差异类型分布 + 事实陈述式医保申诉草稿（docx）**，目标把日处理量从 30 份提升至 90+ 份，且全程规避「扣分 / 判定 / 定罪 / 检察官 / 法官」等西式叙事陷阱，回归中式医保合规沟通语境（**事实陈述 + 复核建议**）。

> 立项概念锚定 NEWS_SEED 切面之「与无纸化归档的字段级对照」；news[52] OfficeCLI 结构化文档读取、news[30] Anthropic Claude 95% 数据分析、news[95] GitHub 烧 CD 归档可靠性。

---

## 干系人

- **医保办对账员**（主用户）：每日处理医保回传扣款清单与院内 HIS、出院小结三方对账，需要可粘贴进工单 / 申诉的事实陈述草稿。
- **信息科集成工程师**（次要）：关心接口契约稳定性、对账可重放、字典版本一致性。
- **质控 / 病案室**：复用同一字段级对齐能力做单病种指标口径核对。

## 触发场景

医保平台下发扣款清单（含 DRG/DIP 入组 + 扣款明细）→ 对账员从院内 HIS 导出该批次住院结算 CSV + 翻拍出院小结 PDF → 手工逐字段核对 → 起草申诉材料（耗时长、易遗漏、表达不一致）。本工具替代前两步手工核对 + 申诉草稿拟稿。

## 最小数据契约

**三源输入**（同批住院事件）：

| 来源 | 格式 | 关键字段 |
|------|------|----------|
| 出院小结 | PDF | 住院号、入出院日期、主要诊断（ICD-10）、手术（ICD-9-CM-3）、抢救次数、抗菌药使用天数 |
| HIS 结算 | CSV（≥3 厂商 schema：卫宁 / 东软 / 创业风格） | 同上字段 + 厂商特有口径 |
| 医保回传 | XML（GB/T 38961 风格，含 DRG/DIP 入组 + 扣款明细） | 同上字段 + DRG/DIP 分组 + 支付标准 + 扣款明细 |

**输出**：

- `reports/diff.json` — 字段级三方对齐 + 差异类型分布 + 置信度
- `reports/complaint.docx` — 事实陈述式医保申诉草稿
- `reports/reconcile_report.pdf` — 字段级三方对齐 PDF（带来源页/行号/节点引用）
- `reports/audit.log` — 完整审计日志（JSONL，可重放）
- `reports/benchmark.json` — 字段级 vs 朴素 row-level F1 对照

## CLI 演示

```bash
# 安装依赖
pip install -e .

# 跑样例
python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile \
    --pdf samples/case_001/discharge.pdf \
    --his samples/case_001/his.csv \
    --xml samples/case_001/medical.xml \
    --vendor a \
    --output reports/

# 一键端到端 demo
make demo
```

## 依赖

- Python 3.11+
- pdfplumber / PyMuPDF / PaddleOCR / pdf2image（PDF + OCR）
- pandas / pydantic（数据模型）
- jinja2 / python-docx / reportlab（模板 + docx + PDF 报告）
- PyYAML / click（配置 + CLI）
- pytest / pytest-cov（测试）

完整依赖见 `pyproject.toml`。

## 运行说明

```bash
# 离线模式（默认，字典 + 正则兜底；不调外部 LLM）
export OFFLINE_MODE=true

# 调 LLM 润色（可选；prompt 严格限定事实陈述）
export API_KEY=<your_key>
export MODEL_NAME=claude-sonnet-4-6
export OFFLINE_MODE=false

python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile ...
```

## 目录结构

```
discharge-tri-reconcile/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── qrcode.jpg
├── config/                     # YAML 配置：字典 / 规则 / 模板 / 厂商 schema
├── discharge_tri_reconcile/    # 主包
│   ├── extract/                # M1: PDF / OCR / CSV / XML / LLM 抽取
│   ├── reconcile/              # M2: 字段对齐 + 规则引擎 + 差异分类 + 置信度
│   ├── draft/                  # M3: 事实陈述模板 + LLM 润色 + docx + 关键词审计
│   ├── cli/                    # M4: click CLI + config loader
│   └── report/                 # M4: pdf_report 报告
├── services/
│   └── pdf-field-extract/      # 衍生 Node.js/TS Fastify 微服务
├── samples/                    # 脱敏三源样例（≥3 套）
├── tests/                      # pytest 单测 + 集成 E2E
└── reports/                    # 输出（运行时生成，发布前清理）
```

## License

MIT

---

## 验收闭环（install → config → use → verify）

四个步骤可拷贝命令，每步在常规开发机/CI 上 30 秒内可跑通。

### 1. Install

```bash
# 依赖(主包 + 测试)
pip install -e .[test]

# 或最低可跑 demo 的依赖(无 LLM、无 OCR)
pip install pdfplumber PyMuPDF pandas pydantic jinja2 python-docx reportlab PyYAML click
```

### 2. Config

```bash
# 离线模式(默认):不调外部 LLM,字典 + 正则兜底即可跑通
export OFFLINE_MODE=true

# 如需 LLM 润色(可选,prompt 严格限定事实陈述):
# export API_KEY=<your_anthropic_key>
# export MODEL_NAME=claude-sonnet-4-6
# export OFFLINE_MODE=false
```

字典版本号 / 厂商 schema 通过 `config/dictionaries/*.yaml` 与 `config/his_vendor_{a,b,c}.yaml` 维护，新增厂商只需新增 YAML，无需改代码。

### 3. Use

```bash
# 跑样例 → 产出 diff.json + complaint.docx + reconcile_report.pdf + audit.log
python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile \
    --pdf samples/case_001/discharge.pdf \
    --his-csv samples/case_001/his.csv \
    --xml samples/case_001/medical.xml \
    --vendor a \
    --offline \
    --reports-dir reports/case_001

# 退出码:0=无差异 / 1=有差异 / 2=数据缺失 / 3=其它错误
echo $?
```

### 4. Verify

```bash
# 一键端到端 demo.sh(断言 4 类差异都触发 + 四件套存在)
make demo

# 单元 + 集成测试 + 覆盖率(期望 ≥80%)
make test

# 申诉 docx 敏感词审计(命中数 == 0 才放行)
make audit-keywords

# 字段级重放一致性(≥1000 抽样,期望 ≥99.5%)
make replay-test

# baseline vs 字段级 benchmark(期望 delta_f1 ≥ 0.2)
make bench
```

**当前实测量化值**（round_041_20260708_043753）：

| 指标 | 期望阈值 | 实测 |
|------|----------|------|
| pytest 全套通过 | 全部 PASS | **345 passed** |
| 行覆盖率 | ≥80% | **87.35%** |
| benchmark 字段级 F1 | ≥ 朴素 + 0.2 | **0.9717 vs 0.2222（delta +0.7494）** |
| benchmark hard_pass | True | **True** |
| 申诉 docx 关键词审计命中数 | == 0 | **0** |
| 字段级重放一致率 | ≥99.5%（≥1000 抽样） | **1.0000（1000/1000）** |
| demo 端到端 4 类差异全触发 | MISSING/CALIBER_MISMATCH/CODE_VERSION_MISMATCH/RANGE_OVERFLOW | **全数触发** |

---

## 关注我们

欢迎扫码关注公众号，获取项目更新与交流加群：

![关注我们](qrcode.jpg)