"""M4-1 CLI 入口 (click).

子命令
======

- ``reconcile``:跑一次三源对账,输出 diff.json / 申诉 docx / 对齐 PDF /
  audit.log + 退出码;
- ``replay``:对同 diff_id 重放对账,做 diff_id 自校验(字段级抽样留
  给 M2-12);
- ``audit-keywords``:对申诉 docx 做敏感词审计,命中返回非零退出码;
- ``stats``:从 audit.log 聚合差异分布(总览 + Top-K)。

退出码约定
========

- ``0`` : 无差异 / 审计命中数 == 0 / 重放一致
- ``1`` : 有差异 / 审计命中数 ≥1
- ``2`` : 输入数据缺失无法对账
- ``3`` : 其它错误(参数错误 / 文件读写失败 / 不可恢复异常)

设计原则
========

- **解析 + 委托**:每个子命令解析自己的参数,核心管线交给
  ``run_reconcile`` 纯函数,便于 CLI / E2E 测试复用
- **离线优先**:默认 ``--offline``;只有显式提供 ``API_KEY`` + 关闭
  ``--offline`` 才会尝试 LLM 调用
- **目录容错**:``--reports-dir`` 不存在时自动创建
"""

from __future__ import annotations

import json
import logging
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import click

from ..__init__ import __version__
from ..cli.config_loader import ReconConfig, load_config
from ..draft.docx_builder import DocxBuilder, DocxBuilderConfig, generate
from ..draft.keyword_audit import DEFAULT_FORBIDDEN_WORDS, KeywordAudit
from ..extract.csv_reader import HisCsvReader
from ..extract.pdf_reader import PdfReader
from ..extract.xml_reader import MedicalXmlReader
from ..reconcile.aligner import AlignedRecord, FieldAligner
from ..reconcile.audit_log import (
    AuditEntry,
    AuditLog,
    compute_diff_id,
)
from ..reconcile.baseline_compare import build_default_engine
from ..reconcile.diff_classifier import DiffRecord, classify_hits
from ..reconcile.replay_deep import (
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    DeepReplayResult,
    deep_replay,
    deep_replay_summary,
)
from ..reconcile.rule_engine import RuleEngine
from ..reconcile.stats import aggregate
from ..report.pdf_report import render_reconcile_pdf


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 退出码常量
# ---------------------------------------------------------------------------
EXIT_OK = 0
EXIT_HAS_DIFF = 1
EXIT_DATA_MISSING = 2
EXIT_ERROR = 3


# ---------------------------------------------------------------------------
# PDF 文本块 → 字段 dict (轻量正则抽取,作为 M1-6 LLM 抽取之前的兜底)
# ---------------------------------------------------------------------------
_PDF_FIELD_PATTERNS: List[Tuple[str, str]] = [
    # (canonical_field, regex) — 在 text_blocks join 后逐条匹配
    ("inpatient_no", r"住院号[:：]\s*(\S+)"),
    ("adm_date", r"入院日期[:：]\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"),
    ("dis_date", r"出院日期[:：]\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"),
    ("primary_dx_code", r"主要诊断\s*ICD-?10[:：]?\s*([A-Z]\d{1,3}(?:\.\d{1,2})?)"),
    ("surgery_code", r"主要手术\s*ICD-?9-?CM-?3[:：]?\s*(\d{1,2}\.\d{1,2})"),
    ("rescue_count", r"抢救次数[:：]\s*(\d+)"),
    ("days", r"住院天数[:：]\s*(\d+)"),
    ("abx_days", r"抗菌药物使用天数[:：]\s*(\d+)"),
]


def _extract_pdf_fields_from_text(pdf_pages) -> dict:
    """从 PdfReader.extract_all() 输出的 PageBlock 列表中正则抽取 8 个 canonical 字段.

    仅取首条记录的字段(出院小结 PDF 通常只描述一次住院事件);
    文本按 ``\\n`` 拼接后逐条正则匹配。命中失败字段保持 ``None``。

    同时抽取 ``字典版本: <version>`` / ``DictVersion: <version>`` 标记,
    写入 ``_locator["dict_version"]``,便于 R08 字典版本一致性校验。
    """
    if not pdf_pages:
        return {}
    full_text = "\n".join(
        blk.text for page in pdf_pages for blk in page.text_blocks
    )
    extracted: dict = {}
    for field_name, pattern in _PDF_FIELD_PATTERNS:
        match = re.search(pattern, full_text)
        if not match:
            extracted[field_name] = None
            continue
        value = match.group(1).strip()
        if field_name in ("rescue_count", "days", "abx_days"):
            try:
                extracted[field_name] = int(value)
            except ValueError:
                extracted[field_name] = None
        else:
            extracted[field_name] = value
    extracted.setdefault("inpatient_no", None)

    # 字典版本(可选,用于 R08 校验)
    version_match = re.search(
        r"(?:字典版本|DictVersion)\s*[:：]\s*(\d{4})",
        full_text,
    )
    if version_match:
        extracted.setdefault("_locator", {})
        extracted["_locator"].setdefault("dict_version", version_match.group(1))

    return extracted


# ---------------------------------------------------------------------------
# 业务核心(pure-ish,易被 CLI / 测试复用)
# ---------------------------------------------------------------------------


def run_reconcile(
    pdf_path: Path,
    his_csv_path: Path,
    medical_xml_path: Path,
    cfg: ReconConfig,
    reports_dir: Path,
) -> Tuple[int, List[DiffRecord]]:
    """跑完整对账管线并落盘五件套。

    Args:
        pdf_path: 出院小结 PDF
        his_csv_path: HIS 厂商结算 CSV
        medical_xml_path: 医保回传 XML
        cfg: 运行时配置(由 ``load_config`` 产出)
        reports_dir: 报告与产物落盘目录(可不存在)

    Returns:
        ``(exit_code, diff_records)`` 元组
    """
    # 1) 三源抽取
    try:
        pdf_reader = PdfReader(pdf_path)
        pdf_pages = pdf_reader.extract_all()
    except Exception as exc:
        logger.error("PDF 抽取失败: %s", exc)
        return EXIT_DATA_MISSING, []

    # PDF 抽取结果 → dict-of-field-per-row 形态,供 FieldAligner.align 接 records_pdf
    # 真实项目中 PDF 抽取还需要 LLM 抽取字段(M1-6);此处使用轻量正则兜底
    # 抽取 8 个 canonical 字段,作为离线 demo / E2E 的最小可用形态。
    records_pdf: List[dict] = []
    if pdf_pages:
        pdf_fields = _extract_pdf_fields_from_text(pdf_pages)
        if pdf_fields:
            records_pdf = [pdf_fields]

    try:
        his_reader = HisCsvReader(
            his_csv_path,
            vendor_config_path=str(Path(cfg.config_dir) / cfg.vendor_yaml()),
        )
        his_records = his_reader.read()
    except Exception as exc:
        logger.error("HIS CSV 解析失败: %s", exc)
        return EXIT_DATA_MISSING, []

    try:
        xml_reader = MedicalXmlReader(medical_xml_path)
        xml_records = xml_reader.read()
    except Exception as exc:
        logger.error("医保 XML 解析失败: %s", exc)
        return EXIT_DATA_MISSING, []

    # 2) 字段对齐 + 规则引擎
    aligner = FieldAligner()
    aligned_records: List[AlignedRecord] = list(
        aligner.align(records_pdf, his_records, xml_records)
    )

    # 加载字典(ICD-10/ICD-9-CM-3/医保目录)以便 R05/R06 命中;
    # build_default_engine 在字典缺失时仍可降级为 RuleEngine(loader=None)。
    try:
        engine = build_default_engine(dict_dir=Path(cfg.config_dir) / "dictionaries")
    except Exception:  # pragma: no cover - 字典缺失兜底
        engine = RuleEngine(loader=None)

    all_diffs: List[DiffRecord] = []
    audit_log = AuditLog()
    audit_log.set_diff_id(
        compute_diff_id(
            {
                "pdf_path": str(pdf_path),
                "his_csv_path": str(his_csv_path),
                "medical_xml_path": str(medical_xml_path),
                "vendor": cfg.vendor,
                "version": __version__,
            }
        )
    )

    for record in aligned_records:
        field_results = engine.check_record(record)
        for field_check in field_results:
            diffs = classify_hits(field_check)
            for diff in diffs:
                all_diffs.append(diff)
                audit_log.entries.append(
                    AuditEntry(
                        diff_id=audit_log.diff_id,
                        inpatient_no=record.inpatient_no
                        or "<EXAMPLE_INP_NO>",
                        field_name=diff.field_name,
                        rule_id=diff.rule_id,
                        diff_type=diff.diff_type,
                        severity=diff.severity,
                        values=dict(diff.values) if diff.values else {},
                        message=diff.message,
                    )
                )

    # 3) 落盘
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "diff.json").write_text(
        json.dumps(
            [d.to_dict() for d in all_diffs],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    audit_log.export(reports_dir / "audit.log")

    # 4) 申诉 docx(仅在有差异时尝试生成)
    if all_diffs:
        try:
            builder = DocxBuilder(config=DocxBuilderConfig())
            builder.build(
                diffs=all_diffs,
                output_path=reports_dir / "complaint.docx",
                hospital_name=cfg.hospital_name,
                report_no=audit_log.diff_id[:8],
            )
        except Exception as exc:
            logger.error("docx 生成失败: %s", exc)

    # 5) 字段级三方对齐 PDF 报告
    try:
        render_reconcile_pdf(
            diff_records=all_diffs,
            audit_log=audit_log,
            output_path=reports_dir / "reconcile_report.pdf",
            title=f"三方对账报告 {audit_log.diff_id[:8]}",
        )
    except Exception as exc:
        logger.error("PDF 报告生成失败: %s", exc)

    stats = aggregate(all_diffs)
    logger.info(
        "reconcile 完成: diffs=%d by_severity=%s",
        stats.total,
        dict(stats.by_severity),
    )

    exit_code = EXIT_HAS_DIFF if all_diffs else EXIT_OK
    return exit_code, all_diffs


# ---------------------------------------------------------------------------
# click 子命令
# ---------------------------------------------------------------------------


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="启用 DEBUG 日志")
@click.version_option(__version__, prog_name="discharge-tri-reconcile")
def main(verbose: bool) -> None:
    """出院三方对账 + 事实陈述式医保申诉草稿生成器."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@main.command()
@click.option(
    "--pdf",
    "pdf_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="出院小结 PDF 路径",
)
@click.option(
    "--his-csv",
    "his_csv_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="HIS 厂商结算 CSV 路径",
)
@click.option(
    "--xml",
    "medical_xml_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="医保回传 XML 路径",
)
@click.option(
    "--vendor",
    "vendor",
    type=click.Choice(["a", "b", "c", "default"]),
    default="default",
    show_default=True,
    help="HIS 厂商 schema 标识(对应 config/his_vendor_*.yaml)",
)
@click.option(
    "--offline/--online",
    "offline",
    default=None,
    help="强制离线(跳过 LLM);默认 None 时按 OFFLINE_MODE 环境变量推断",
)
@click.option(
    "--reports-dir",
    "reports_dir",
    type=click.Path(path_type=Path),
    default=Path("reports"),
    show_default=True,
    help="报告与产物落盘目录",
)
@click.option(
    "--config-dir",
    "config_dir",
    type=click.Path(path_type=Path),
    default=Path("config"),
    show_default=True,
    help="config 目录(HIS 厂商 schema + 字典)",
)
def reconcile(
    pdf_path: Path,
    his_csv_path: Path,
    medical_xml_path: Path,
    vendor: str,
    offline: Optional[bool],
    reports_dir: Path,
    config_dir: Path,
) -> None:
    """跑一次三源对账并产出 diff.json / 申诉 docx / 三方对齐 PDF / audit.log."""
    cfg = load_config(
        vendor=vendor,
        offline=offline,
        config_dir=str(config_dir),
    )
    exit_code, _ = run_reconcile(
        pdf_path=pdf_path,
        his_csv_path=his_csv_path,
        medical_xml_path=medical_xml_path,
        cfg=cfg,
        reports_dir=reports_dir,
    )
    sys.exit(exit_code)


@main.command(name="audit-keywords")
@click.argument(
    "docx_path",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--word-list",
    "word_list",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="自定义敏感词列表 YAML;为空时用内置 DEFAULT_FORBIDDEN_WORDS",
)
def audit_keywords(docx_path: Path, word_list: Optional[Path]) -> None:
    """审计 docx 中的敏感词(扣分/违规/判定 等);命中数 == 0 才放行."""
    try:
        from docx import Document  # type: ignore[import-not-found]

        doc = Document(str(docx_path))
        text = "\n".join(p.text for p in doc.paragraphs)
    except Exception as exc:
        click.echo(f"读取 docx 失败: {exc}", err=True)
        sys.exit(EXIT_ERROR)

    words: Optional[Sequence[str]] = None
    if word_list is not None:
        import yaml as _yaml

        data = _yaml.safe_load(word_list.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict) and "words" in data:
            words = list(data["words"])
        elif isinstance(data, list):
            words = list(data)
    if words is None:
        words = list(DEFAULT_FORBIDDEN_WORDS)

    audit = KeywordAudit(words=words)
    result = audit.audit(text)
    click.echo(
        f"docx={docx_path} scanned={result.scanned_chars} "
        f"hits={result.forbidden_count}"
    )
    for hit in result.hits:
        click.echo(f"  - [{hit.word} @ {hit.position}] {hit.context!r}")
    sys.exit(EXIT_OK if result.forbidden_count == 0 else EXIT_HAS_DIFF)


@main.command(name="audit-keywords-depth")
@click.argument(
    "docx_path",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--word-list",
    "word_list",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="自定义敏感词族 YAML;为空时用内置 DEFAULT_FORBIDDEN_FAMILIES",
)
@click.option(
    "--context-window",
    "context_window",
    type=int,
    default=30,
    show_default=True,
    help="命中位置前后各 N 字符的上下文窗口",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="输出格式:text / json",
)
def audit_keywords_depth(
    docx_path: Path,
    word_list: Optional[Path],
    context_window: int,
    output_format: str,
) -> None:
    """深度审计 docx 中的敏感词族(族归并 + 句号级位置 + 上下文窗口)."""
    from ..draft.keyword_audit_depth import (
        KeywordAuditDepth as _DepthAudit,
        WordFamily,
    )

    try:
        from docx import Document  # type: ignore[import-not-found]

        doc = Document(str(docx_path))
        text = "\n".join(p.text for p in doc.paragraphs)
    except Exception as exc:
        click.echo(f"读取 docx 失败: {exc}", err=True)
        sys.exit(EXIT_ERROR)

    families = None
    if word_list is not None:
        try:
            from ..draft.keyword_audit_depth import load_word_families

            families = load_word_families(word_list)
        except Exception as exc:
            click.echo(f"加载 word-list 失败: {exc}", err=True)
            sys.exit(EXIT_ERROR)

    try:
        audit = _DepthAudit(families=families, context_window=context_window)
    except Exception as exc:
        click.echo(f"构造审计器失败: {exc}", err=True)
        sys.exit(EXIT_ERROR)

    result = audit.audit(text)
    if output_format == "json":
        import json as _json

        click.echo(_json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        click.echo(
            f"docx={docx_path} scanned={result.scanned_chars} "
            f"sentences={result.sentence_count} "
            f"families={result.forbidden_count} variants={result.hit_variant_count}"
        )
        if result.forbidden_families:
            click.echo(f"命中族(去重): {', '.join(result.forbidden_families)}")
        for hit in result.hits:
            click.echo(
                f"  - [{hit.word} → {hit.family} @ pos={hit.position} "
                f"sent={hit.sentence_index}:{hit.sentence_position}] "
                f"{hit.context!r}"
            )
    sys.exit(EXIT_OK if result.forbidden_count == 0 else EXIT_HAS_DIFF)


@main.command()
@click.option(
    "--audit-log",
    "audit_log_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="audit.log(JSONL)路径",
)
@click.option(
    "--top-k",
    "top_k",
    type=int,
    default=5,
    show_default=True,
    help="Top-K(按字段 + 按差异类型)",
)
def stats(audit_log_path: Path, top_k: int) -> None:
    """从 audit.log 聚合差异分布(总览 + Top-K)."""
    log = AuditLog.load(audit_log_path)
    diffs: List[DiffRecord] = []
    for e in log.entries:
        diffs.append(
            DiffRecord(
                diff_id=e.diff_id,
                inpatient_no=e.inpatient_no or "",
                field_name=e.field_name,
                diff_type=e.diff_type,
                rule_id=e.rule_id,
                severity=e.severity,
                values=dict(e.values) if e.values else {},
                message=e.message,
            )
        )
    s = aggregate(diffs)
    click.echo(f"total={s.total}")
    click.echo(f"by_severity={dict(s.by_severity)}")
    click.echo("by_type:")
    for k, v in s.by_type.items():
        click.echo(f"  - {k}: count={v.count} ratio={v.ratio:.4f}")
    by_field_top = Counter(s.by_field).most_common(top_k)
    click.echo(f"by_field_top{top_k}: {by_field_top}")
    sys.exit(EXIT_OK)


@main.command()
@click.argument(
    "audit_log_path",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--pdf",
    "pdf_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="出院小结 PDF 路径(可选;提供时启用 M2-12 字段级抽样重放)",
)
@click.option(
    "--his-csv",
    "his_csv_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="HIS 厂商结算 CSV 路径(可选;与 --pdf 配套使用)",
)
@click.option(
    "--xml",
    "medical_xml_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="医保回传 XML 路径(可选;与 --pdf 配套使用)",
)
@click.option(
    "--vendor",
    "vendor",
    type=click.Choice(["a", "b", "c", "default"]),
    default="default",
    show_default=True,
    help="HIS 厂商 schema(与 --pdf 配套使用,影响 diff_id)",
)
@click.option(
    "--samples",
    "samples",
    type=int,
    default=DEFAULT_SAMPLE_SIZE,
    show_default=True,
    help="重放抽样规模(字段级,默认 1000)",
)
@click.option(
    "--seed",
    "seed",
    type=int,
    default=DEFAULT_SAMPLE_SEED,
    show_default=True,
    help="抽样随机种子(便于 CI 复现,默认 42)",
)
@click.option(
    "--threshold",
    "threshold",
    type=float,
    default=None,
    help="一致率阈值(默认 0.995)",
)
def replay(
    audit_log_path: Path,
    pdf_path: Optional[Path],
    his_csv_path: Optional[Path],
    medical_xml_path: Optional[Path],
    vendor: str,
    samples: int,
    seed: int,
    threshold: Optional[float],
) -> None:
    """对 audit.log 重放一致性校验.

    \b
    两种模式:
    1) 仅 audit.log:历史查询(diff_id 自校验,无字段级抽样)
    2) audit.log + --pdf/--his-csv/--xml/--vendor:M2-12 字段级抽样重放
      (diff_id 重算 + ≥samples 条字段级比对,一致率 ≥ 阈值则 PASS)
    """
    log = AuditLog.load(audit_log_path)
    if not log.entries:
        click.echo("audit.log 为空,无 diff 可重放", err=True)
        sys.exit(EXIT_DATA_MISSING)

    # 模式 1: 仅历史查询(diff_id 自校验,要求单一 diff_id)
    if pdf_path is None or his_csv_path is None or medical_xml_path is None:
        ids = {e.diff_id for e in log.entries}
        if len(ids) != 1:
            click.echo(
                f"audit.log 含 {len(ids)} 种 diff_id(应仅 1);"
                f"如需字段级抽样请提供 --pdf/--his-csv/--xml",
                err=True,
            )
            sys.exit(EXIT_HAS_DIFF)
        click.echo(
            f"replay OK: diff_id={log.diff_id!r} entries={len(log.entries)} "
            f"({samples=};字段级抽样需提供三源路径)"
        )
        sys.exit(EXIT_OK)

    # 模式 2: 字段级抽样重放(M2-12)
    cfg = load_config(vendor=vendor, offline=True, config_dir="config")
    _, replayed_diffs = run_reconcile(
        pdf_path=pdf_path,
        his_csv_path=his_csv_path,
        medical_xml_path=medical_xml_path,
        cfg=cfg,
        reports_dir=Path(tempfile.mkdtemp(prefix="replay_")),
    )
    # DiffRecord → AuditEntry 转换(供 deep_replay 比对)
    replayed_entries: List[AuditEntry] = [
        AuditEntry(
            diff_id=log.diff_id,
            inpatient_no=d.inpatient_no or "<EXAMPLE_INP_NO>",
            field_name=d.field_name,
            rule_id=d.rule_id,
            diff_type=d.diff_type,
            severity=d.severity,
            values=dict(d.values) if d.values else {},
            message=d.message,
        )
        for d in replayed_diffs
    ]
    input_files = {
        "pdf_path": str(pdf_path),
        "his_csv_path": str(his_csv_path),
        "medical_xml_path": str(medical_xml_path),
        "vendor": vendor,
        "version": __version__,
    }
    result: DeepReplayResult = deep_replay(
        input_files=input_files,
        historical_entries=list(log.entries),
        replayed_entries=replayed_entries,
        samples=samples,
        seed=seed,
        threshold=threshold if threshold is not None else 0.995,
    )
    click.echo(deep_replay_summary(result))
    if result.note:
        click.echo(f"note: {result.note}")
    sys.exit(EXIT_OK if result.passed else EXIT_HAS_DIFF)


@main.command(name="rule-list")
@click.option(
    "--rules-file",
    "rules_file",
    type=click.Path(path_type=Path),
    default=Path("config/rules.yaml"),
    show_default=True,
    help="规则 DSL 文件(config/rules.yaml)",
)
@click.option(
    "--enabled-only",
    "enabled_only",
    is_flag=True,
    help="仅列出 enabled=true 的规则",
)
def rule_list(rules_file: Path, enabled_only: bool) -> None:
    """列出 rules.yaml 中声明的规则(id / name / severity / enabled)."""
    from ..reconcile.rule_dsl import RuleSchemaError, RuleSet

    try:
        rs = RuleSet.from_file(rules_file)
    except (FileNotFoundError, RuleSchemaError) as exc:
        click.echo(f"加载规则失败: {exc}", err=True)
        sys.exit(EXIT_ERROR)

    enabled_ids = set(rs.enabled_rule_ids())
    shown = 0
    click.echo(f"规则文件={rules_file} 共 {len(rs.rules)} 条(启用 {len(enabled_ids)} 条):")
    for r in rs.rules:
        if enabled_only and not r.enabled:
            continue
        flag = "✓" if r.enabled else "✗"
        click.echo(f"  [{flag}] {r.id} {r.severity:<4} {r.name}")
        if r.description:
            click.echo(f"        {r.description}")
        shown += 1
    click.echo(f"(已显示 {shown} 条)")
    sys.exit(EXIT_OK)


@main.command(name="rule-reload")
@click.option(
    "--rules-file",
    "rules_file",
    type=click.Path(exists=True, path_type=Path),
    default=Path("config/rules.yaml"),
    show_default=True,
    help="规则 DSL 文件(config/rules.yaml)",
)
def rule_reload(rules_file: Path) -> None:
    """校验并热加载 rules.yaml(schema 校验通过则回显启用规则集合).

    用于修改 rules.yaml 后确认新配置合法且启用规则符合预期;进程内长驻
    服务可调用 ``RuleSet.hot_reload()`` 达到同等效果。
    """
    from ..reconcile.rule_dsl import RuleSchemaError, RuleSet

    try:
        rs = RuleSet.from_file(rules_file)
        # 二次探测热加载路径(首次 from_file 已加载,这里演示 no-change 分支)
        changed = rs.hot_reload()
    except (FileNotFoundError, RuleSchemaError) as exc:
        click.echo(f"热加载失败(schema 校验未通过): {exc}", err=True)
        sys.exit(EXIT_ERROR)

    enabled = rs.enabled_rule_ids()
    click.echo(
        f"rule-reload OK: file={rules_file} total={len(rs.rules)} "
        f"enabled={enabled} changed_since_first_load={changed}"
    )
    sys.exit(EXIT_OK)


if __name__ == "__main__":  # pragma: no cover
    main()
