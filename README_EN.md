# discharge-tri-reconcile (Discharge Three-Party Reconciliation · Factual Statement Medical Insurance Appeal Draft Generator)

A CLI tool aimed at **medical insurance reconciliation clerks at tertiary hospitals**: it **automatically aligns fields across three sources — discharge summary PDF / HIS settlement CSV / medical insurance platform return XML** — and outputs **a field-level three-party semantic alignment table + difference-type distribution + factual-statement medical insurance appeal draft (docx)**. The goal is to lift daily throughput from 30 cases to 90+ cases, while avoiding Western narrative traps such as "deduction / judgment / conviction / prosecutor / judge", and returning to the Chinese medical insurance compliance communication context (**factual statement + review suggestions**).

> Concept anchored to the NEWS_SEED slice "field-level cross-checking with paperless archiving"; news[52] OfficeCLI structured document reading, news[30] Anthropic Claude 95% data analysis, news[95] GitHub burned-CD archival reliability.

---

## Stakeholders

- **Medical insurance reconciliation clerk** (primary user): handles daily medical insurance return deduction lists and reconciles them across the in-hospital HIS and discharge summaries; needs a factual-statement draft that can be pasted into tickets / appeals.
- **Information department integration engineer** (secondary): cares about interface contract stability, replayable reconciliation, and dictionary version consistency.
- **Quality control / medical records office**: reuses the same field-level alignment capability to verify single-disease indicator calibers.

## Triggering Scenario

The medical insurance platform issues a deduction list (containing DRG/DIP grouping + deduction details) → the reconciliation clerk exports the same batch of inpatient settlements as CSV from the in-hospital HIS and photographs the discharge summary PDFs → manually verifies field by field → drafts appeal materials (time-consuming, error-prone, inconsistent in tone). This tool replaces the first two manual steps + the appeal draft authoring.

## Minimum Data Contract

**Three-source input** (same batch of inpatient events):

| Source | Format | Key Fields |
|------|------|----------|
| Discharge summary | PDF | Inpatient number, admission/discharge dates, primary diagnosis (ICD-10), surgery (ICD-9-CM-3), number of rescues, antibiotic usage days |
| HIS settlement | CSV (≥3 vendor schemas: Winning / Neusoft / Chuangye style) | Same fields + vendor-specific caliber |
| Insurance return | XML (GB/T 38961 style, with DRG/DIP grouping + deduction details) | Same fields + DRG/DIP grouping + payment standard + deduction details |

**Outputs**:

- `reports/diff.json` — field-level three-party alignment + difference-type distribution + confidence
- `reports/complaint.docx` — factual-statement medical insurance appeal draft
- `reports/reconcile_report.pdf` — field-level three-party alignment PDF (with source page/row/node references)
- `reports/audit.log` — full audit log (JSONL, replayable)
- `reports/benchmark.json` — field-level vs naive row-level F1 comparison

## CLI Demo

```bash
# Install dependencies
pip install -e .

# Run a sample
python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile \
    --pdf samples/case_001/discharge.pdf \
    --his samples/case_001/his.csv \
    --xml samples/case_001/medical.xml \
    --vendor a \
    --output reports/

# One-shot end-to-end demo
make demo
```

## Dependencies

- Python 3.11+
- pdfplumber / PyMuPDF / PaddleOCR / pdf2image (PDF + OCR)
- pandas / pydantic (data model)
- jinja2 / python-docx / reportlab (templates + docx + PDF report)
- PyYAML / click (config + CLI)
- pytest / pytest-cov (testing)

See `pyproject.toml` for the full dependency list.

## Running

```bash
# Offline mode (default, dictionary + regex fallback; no external LLM)
export OFFLINE_MODE=true

# LLM polishing (optional; prompt strictly limited to factual statements)
export API_KEY=<your_key>
export MODEL_NAME=claude-sonnet-4-6
export OFFLINE_MODE=false

python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile ...
```

## Directory Structure

```
discharge-tri-reconcile/
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── qrcode.jpg
├── config/                     # YAML config: dictionaries / rules / templates / vendor schemas
├── discharge_tri_reconcile/    # Main package
│   ├── extract/                # M1: PDF / OCR / CSV / XML / LLM extraction
│   ├── reconcile/              # M2: field alignment + rule engine + difference classification + confidence
│   ├── draft/                  # M3: factual-statement templates + LLM polish + docx + keyword audit
│   ├── cli/                    # M4: click CLI + config loader
│   └── report/                 # M4: pdf_report
├── services/
│   └── pdf-field-extract/      # Derived Node.js/TS Fastify microservice
├── samples/                    # Desensitized three-source samples (≥3 sets)
├── tests/                      # pytest unit tests + E2E integration
└── reports/                    # Output (generated at runtime; cleaned before release)
```

## License

MIT

---

## Acceptance Loop (install → config → use → verify)

Four copy-paste-runnable steps, each completing within 30 seconds on a typical dev machine / CI.

### 1. Install

```bash
# Full deps (main package + testing)
pip install -e .[test]

# Or minimal deps to run the demo (no LLM, no OCR)
pip install pdfplumber PyMuPDF pandas pydantic jinja2 python-docx reportlab PyYAML click
```

### 2. Config

```bash
# Offline mode (default): no external LLM, dictionary + regex fallback is enough
export OFFLINE_MODE=true

# If LLM polishing is needed (optional; prompt strictly limited to factual statements):
# export API_KEY=<your_anthropic_key>
# export MODEL_NAME=claude-sonnet-4-6
# export OFFLINE_MODE=false
```

Dictionary versions / vendor schemas are maintained via `config/dictionaries/*.yaml` and `config/his_vendor_{a,b,c}.yaml`; adding a new vendor only requires adding a YAML — no code changes.

### 3. Use

```bash
# Run sample → produce diff.json + complaint.docx + reconcile_report.pdf + audit.log
python -m discharge_tri_reconcile.cli.reconcile_cmd reconcile \
    --pdf samples/case_001/discharge.pdf \
    --his-csv samples/case_001/his.csv \
    --xml samples/case_001/medical.xml \
    --vendor a \
    --offline \
    --reports-dir reports/case_001

# Exit code: 0 = no differences / 1 = has differences / 2 = data missing / 3 = other errors
echo $?
```

### 4. Verify

```bash
# One-shot end-to-end demo.sh (asserts all 4 difference types triggered + the four artifacts exist)
make demo

# Unit + integration tests + coverage (expected ≥80%)
make test

# Complaint docx sensitive-word audit (must hit == 0 to pass)
make audit-keywords

# Field-level replay consistency (≥1000 samples, expected ≥99.5%)
make replay-test

# Baseline vs field-level benchmark (expected delta_f1 ≥ 0.2)
make bench
```

**Current measured quantitative values** (round_041_20260708_043753):

| Metric | Expected Threshold | Measured |
|------|----------|------|
| Full pytest suite passes | All PASS | **345 passed** |
| Line coverage | ≥80% | **87.35%** |
| Benchmark field-level F1 | ≥ naive + 0.2 | **0.9717 vs 0.2222 (delta +0.7494)** |
| Benchmark hard_pass | True | **True** |
| Complaint docx keyword-audit hit count | == 0 | **0** |
| Field-level replay consistency | ≥99.5% (≥1000 samples) | **1.0000 (1000/1000)** |
| Demo E2E — all 4 difference types triggered | MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH / RANGE_OVERFLOW | **All triggered** |

---

## Follow Us

Scan the QR code to follow our official account for updates and community access:

![Follow Us](qrcode.jpg)