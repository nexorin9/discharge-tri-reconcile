"""M3-2 · 事实陈述式 jinja2 模板深度化（多场景 + 多医院模板适配）.

设计原则（强制）
=================

- **场景拆分**：把单条差异按 4 大差异类型（MISSING / CALIBER_MISMATCH /
  CODE_VERSION_MISMATCH / RANGE_OVERFLOW）拆为独立子模板，每个场景
  单独 ``.md.j2`` 文件，便于运维审阅。
- **多医院适配**：每个医院可单独配置抬头/落款/报告编号格式等
  （``config/templates/hospital_<id>.yaml``）；默认 ``hospital_default``。
- **强制事实陈述**：每个场景模板与适配模板均经过「不包含敏感词族」审计；
  渲染后再做 ``contains_forbidden`` 检查，命中即抛 ``FactualSentenceError``。
- **不引入推断**：模板不含「应当」「显然」「涉嫌」等主观判断；建议语气用
  「建议复核」「请核实」等中性表述。
- **可追源**：每条差异的 ``source`` 字段保留 PDF 页码 / CSV 行号 / XML XPath，
  便于申诉材料引用。

公开 API
========

- ``TemplateRenderer``：多场景 + 多医院适配模板渲染器
- ``FactualSentenceError``：渲染结果包含敏感词时抛出
- ``SCENARIO_TEMPLATE_FILES``：场景 → 文件名映射常量
- ``DEFAULT_HOSPITAL_ID``：默认医院 ID 常量
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

try:  # jinja2 是核心依赖；pyproject 中已声明
    from jinja2 import Environment, FileSystemLoader, StrictUndefined, Template
except ImportError as exc:  # pragma: no cover - 部署时一定会装
    raise ImportError(
        "缺少 jinja2 依赖，请运行 `pip install jinja2`"
    ) from exc

try:
    import yaml  # PyYAML
except ImportError as exc:  # pragma: no cover
    raise ImportError("缺少 PyYAML 依赖，请运行 `pip install PyYAML`") from exc

# 关键词审计：复用 M3 的 KeywordAudit 防止重复实现
from .keyword_audit import DEFAULT_FORBIDDEN_WORDS, contains_forbidden


# ---------------------------------------------------------------------------
# 常量：场景 → 模板文件名映射 + 默认医院 ID
# ---------------------------------------------------------------------------

SCENARIO_TEMPLATE_FILES: Dict[str, str] = {
    "MISSING": "missing.md.j2",
    "CALIBER_MISMATCH": "caliber_mismatch.md.j2",
    "CODE_VERSION_MISMATCH": "code_version_mismatch.md.j2",
    "RANGE_OVERFLOW": "range_overflow.md.j2",
}

# 多标签场景（如同时 MISSING 和 RANGE_OVERFLOW）渲染顺序（先 MISSING 再 RANGE_OVERFLOW）
SCENARIO_RENDER_ORDER: Tuple[str, ...] = (
    "MISSING",
    "CALIBER_MISMATCH",
    "CODE_VERSION_MISMATCH",
    "RANGE_OVERFLOW",
)

DEFAULT_HOSPITAL_ID = "default"


# ---------------------------------------------------------------------------
# 异常：渲染结果命中敏感词
# ---------------------------------------------------------------------------


class FactualSentenceError(ValueError):
    """渲染结果命中敏感词族（违反事实陈述原则）."""

    def __init__(self, message: str, hits: Optional[Sequence[str]] = None) -> None:
        super().__init__(message)
        self.hits: Tuple[str, ...] = tuple(hits or ())


# ---------------------------------------------------------------------------
# 医院模板数据结构
# ---------------------------------------------------------------------------


@dataclass
class HospitalTemplate:
    """单家医院的抬头 / 落款 / 格式适配."""

    hospital_id: str = DEFAULT_HOSPITAL_ID
    hospital_name: str = "某三甲医院"
    department: str = "医保办"
    contact: str = "内线 0000"
    report_title: str = "医保结算差异申诉材料"
    report_no_prefix: str = "RPT"
    show_report_no: bool = True
    show_department_in_footer: bool = True
    # 落款后是否补「—— 完 ——」分隔线
    show_finish_separator: bool = True
    # extra：医院可自定义额外字段（如投诉受理编码等）
    extra: Dict[str, Any] = field(default_factory=dict)


def default_hospital_template() -> HospitalTemplate:
    """构建一个保守默认的 ``HospitalTemplate``（不依赖任何 YAML）."""
    return HospitalTemplate()


# ---------------------------------------------------------------------------
# TemplateRenderer
# ---------------------------------------------------------------------------


class TemplateRenderer:
    """事实陈述式 jinja2 渲染器（多场景 + 多医院）.

    Parameters
    ----------
    template_dir : str | Path
        模板根目录，含 ``*.md.j2``（场景子模板）与 ``hospital_*.yaml``（医院适配）。
        默认 ``config/templates``（相对当前工作目录）。
    forbidden_words : Sequence[str] | None
        自定义敏感词列表；缺省复用 ``draft.keyword_audit.DEFAULT_FORBIDDEN_WORDS``。
    auto_factual_check : bool
        是否在 ``render`` 后做事实陈述审计；命中敏感词抛 ``FactualSentenceError``。
    """

    def __init__(
        self,
        template_dir: str | Path = "config/templates",
        forbidden_words: Optional[Sequence[str]] = None,
        auto_factual_check: bool = True,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.auto_factual_check = auto_factual_check
        self.forbidden_words: Tuple[str, ...] = tuple(
            forbidden_words if forbidden_words is not None else DEFAULT_FORBIDDEN_WORDS
        )

        if not self.template_dir.exists():
            raise FileNotFoundError(
                f"模板目录不存在: {self.template_dir.resolve()}"
            )

        # jinja2 环境：strict 模式 + 文件系统加载器
        self._env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=False,  # 纯中文文本不需 HTML 转义；docx 写入时再处理
            keep_trailing_newline=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )

        # 缓存：场景子模板（首次访问时加载）
        self._scenario_cache: Dict[str, Template] = {}
        # 缓存：医院适配（首次访问时加载）
        self._hospital_cache: Dict[str, HospitalTemplate] = {}

    # -----------------------------------------------------------------------
    # 场景子模板加载
    # -----------------------------------------------------------------------

    def _load_scenario_template(self, diff_type: str) -> Template:
        """加载场景子模板（带缓存）."""
        # 多标签聚合：CALIBER_* 子类全部复用父类模板
        canonical = self._canonical_scenario(diff_type)
        if canonical in self._scenario_cache:
            return self._scenario_cache[canonical]

        filename = SCENARIO_TEMPLATE_FILES.get(canonical)
        if filename is None:
            raise ValueError(
                f"未知差异类型 {diff_type!r}；可用场景："
                f"{list(SCENARIO_TEMPLATE_FILES.keys())}"
            )
        template_path = self.template_dir / filename
        if not template_path.exists():
            raise FileNotFoundError(
                f"场景模板缺失: {template_path.resolve()}"
            )

        template = self._env.get_template(filename)
        self._scenario_cache[canonical] = template
        return template

    @staticmethod
    def _canonical_scenario(diff_type: str) -> str:
        """将差异类型归一到 4 大场景."""
        if not diff_type:
            return "MISSING"
        upper = str(diff_type).upper()
        # CALIBER_* 子类映射回父类模板
        if upper in {"CALIBER_DX", "CALIBER_RESCUE", "CALIBER_ABX"}:
            return "CALIBER_MISMATCH"
        return upper

    def list_scenarios(self) -> Tuple[str, ...]:
        """返回当前可用场景列表（按 ``SCENARIO_RENDER_ORDER`` 排序）."""
        present = [s for s in SCENARIO_RENDER_ORDER if s in SCENARIO_TEMPLATE_FILES]
        # 自定义 YAML 模板若注册更多场景也允许加载；此处只列内置 4 类
        return tuple(present)

    # -----------------------------------------------------------------------
    # 医院适配加载
    # -----------------------------------------------------------------------

    def _load_hospital_template(self, hospital_id: str) -> HospitalTemplate:
        """加载医院适配（带缓存）."""
        hid = (hospital_id or DEFAULT_HOSPITAL_ID).strip().lower() or DEFAULT_HOSPITAL_ID
        if hid in self._hospital_cache:
            return self._hospital_cache[hid]

        yaml_filename = f"hospital_{hid}.yaml"
        yaml_path = self.template_dir / yaml_filename
        if not yaml_path.exists():
            # 找不到指定医院 → 回退默认
            hid = DEFAULT_HOSPITAL_ID
            yaml_filename = f"hospital_{hid}.yaml"
            yaml_path = self.template_dir / yaml_filename
            if not yaml_path.exists():
                # 也没有默认 → 使用代码兜底
                ht = default_hospital_template()
                self._hospital_cache[hid] = ht
                return ht

        with yaml_path.open("r", encoding="utf-8") as fp:
            raw = yaml.safe_load(fp) or {}

        ht = HospitalTemplate(
            hospital_id=str(raw.get("hospital_id", hid)),
            hospital_name=str(raw.get("hospital_name", "某三甲医院")),
            department=str(raw.get("department", "医保办")),
            contact=str(raw.get("contact", "内线 0000")),
            report_title=str(raw.get("report_title", "医保结算差异申诉材料")),
            report_no_prefix=str(raw.get("report_no_prefix", "RPT")),
            show_report_no=bool(raw.get("show_report_no", True)),
            show_department_in_footer=bool(raw.get("show_department_in_footer", True)),
            show_finish_separator=bool(raw.get("show_finish_separator", True)),
            extra=dict(raw.get("extra", {}) or {}),
        )
        self._hospital_cache[ht.hospital_id] = ht
        return ht

    def list_hospitals(self) -> Tuple[str, ...]:
        """返回当前可识别的医院 ID 列表（含 default 与所有 ``hospital_*.yaml``）."""
        ids = {DEFAULT_HOSPITAL_ID}
        for path in self.template_dir.glob("hospital_*.yaml"):
            stem = path.stem  # e.g. hospital_default
            if stem.startswith("hospital_"):
                hid = stem[len("hospital_"):].strip().lower()
                if hid:
                    ids.add(hid)
        return tuple(sorted(ids))

    # -----------------------------------------------------------------------
    # DiffRecord → TemplateVar
    # -----------------------------------------------------------------------

    @staticmethod
    def _extract_source(diff: Any) -> Dict[str, str]:
        """从 DiffRecord.values 抽取 source_* 字段；缺省空串."""
        if not hasattr(diff, "values") or not isinstance(diff.values, dict):
            return {"pdf": "", "csv": "", "xml": ""}
        raw = diff.values or {}
        pdf_src = (
            raw.get("source_pdf_page")
            or raw.get("source_pdf_bbox")
            or raw.get("source_pdf", "")
        )
        csv_src = raw.get("source_csv_row") or raw.get("source_csv", "")
        xml_src = raw.get("source_xml_xpath") or raw.get("source_xml", "")
        return {
            "pdf": str(pdf_src or ""),
            "csv": str(csv_src or ""),
            "xml": str(xml_src or ""),
        }

    @staticmethod
    def _extract_values(diff: Any) -> Dict[str, Any]:
        """从 DiffRecord.values 抽 pdf/his/xml 三源值；缺省空."""
        if not hasattr(diff, "values") or not isinstance(diff.values, dict):
            return {"pdf": "", "his": "", "xml": ""}
        raw = diff.values or {}
        return {
            "pdf": raw.get("pdf", ""),
            "his": raw.get("his", ""),
            "xml": raw.get("xml", ""),
        }

    def to_template_vars(self, diff: Any) -> Dict[str, Any]:
        """把 ``DiffRecord`` 转为模板输入 dict（不依赖 ``template.TemplateInput``）."""
        return {
            "inpatient_no": str(getattr(diff, "inpatient_no", "") or ""),
            "field_name": str(getattr(diff, "field_name", "") or ""),
            "diff_type": str(getattr(diff, "diff_type", "") or "UNKNOWN"),
            "rule_id": str(getattr(diff, "rule_id", "") or "-"),
            "rule_name": str(getattr(diff, "rule_name", "") or "-"),
            "reason": str(getattr(diff, "reason", "") or "-"),
            "values": self._extract_values(diff),
            "source": self._extract_source(diff),
            "severity": str(getattr(diff, "severity", "") or "FAIL"),
        }

    # -----------------------------------------------------------------------
    # 单场景渲染
    # -----------------------------------------------------------------------

    def render_scenario(self, diff: Any, diff_type: Optional[str] = None) -> str:
        """渲染单条 ``DiffRecord`` 的指定场景子模板."""
        canonical = self._canonical_scenario(diff_type or getattr(diff, "diff_type", "") or "MISSING")
        template = self._load_scenario_template(canonical)
        vars = self.to_template_vars(diff)
        vars["canonical_diff_type"] = canonical
        rendered = template.render(diff=vars).strip()
        self._audit_or_raise(rendered, context=f"scenario={canonical}")
        return rendered

    # -----------------------------------------------------------------------
    # 多场景渲染（同一 diff 可同时命中多个标签 → 多段拼接）
    # -----------------------------------------------------------------------

    def render_scenarios(self, diff: Any, diff_types: Optional[Sequence[str]] = None) -> str:
        """按 ``SCENARIO_RENDER_ORDER`` 顺序渲染多个场景并拼接."""
        if diff_types is None:
            primary = getattr(diff, "diff_type", "") or "MISSING"
            diff_types = [primary]
        # 去重 + 按统一顺序
        unique = {self._canonical_scenario(t) for t in diff_types if t}
        ordered = [t for t in SCENARIO_RENDER_ORDER if t in unique]
        # 未在 SCENARIO_RENDER_ORDER 的额外类型追加末尾
        for t in unique:
            if t not in ordered:
                ordered.append(t)

        blocks: list[str] = []
        for t in ordered:
            blocks.append(self.render_scenario(diff, diff_type=t))
        joined = "\n\n".join(blocks).strip()
        self._audit_or_raise(joined, context="scenarios-multi")
        return joined

    # -----------------------------------------------------------------------
    # 抬头 / 落款（医院适配）
    # -----------------------------------------------------------------------

    def render_header(self, vars: Mapping[str, Any], hospital_id: str = DEFAULT_HOSPITAL_ID) -> str:
        """按医院适配渲染抬头（医院名 + 报告标题 + 报告编号 + 日期 + 涉及住院号）."""
        ht = self._load_hospital_template(hospital_id)
        merged = {
            "hospital_name": ht.hospital_name,
            "department": ht.department,
            "report_title": ht.report_title,
            "report_no_prefix": ht.report_no_prefix,
            "show_report_no": ht.show_report_no,
            "report_no": str(vars.get("report_no", "RPT-0000-0000")),
            "report_date": str(vars.get("report_date", "1970-01-01")),
            "inpatient_no": str(vars.get("inpatient_no", "（未提供）")),
            "extra": ht.extra,
        }
        # 抬头使用内联模板（避免依赖额外文件）
        out = self._inline_header_template().render(**merged).strip()
        self._audit_or_raise(out, context="header")
        return out

    def render_footer(self, vars: Mapping[str, Any], hospital_id: str = DEFAULT_HOSPITAL_ID) -> str:
        """按医院适配渲染落款."""
        ht = self._load_hospital_template(hospital_id)
        separator = "—— 完 ——" if ht.show_finish_separator else ""
        merged = {
            "hospital_name": ht.hospital_name,
            "department": ht.department,
            "contact": str(vars.get("contact", ht.contact)),
            "sign_date": str(vars.get("sign_date", "1970-01-01")),
            "show_department_in_footer": ht.show_department_in_footer,
            "show_finish_separator": ht.show_finish_separator,
            "separator": separator,
            "extra": ht.extra,
        }
        out = self._inline_footer_template().render(**merged).strip()
        self._audit_or_raise(out, context="footer")
        return out

    # -----------------------------------------------------------------------
    # 完整渲染（抬头 + 多 diffs 正文 + 落款）
    # -----------------------------------------------------------------------

    def render(
        self,
        diffs: Sequence[Any],
        header_vars: Optional[Mapping[str, Any]] = None,
        hospital_id: str = DEFAULT_HOSPITAL_ID,
    ) -> str:
        """完整渲染：抬头 + 多 diffs 事实陈述正文 + 落款.

        Parameters
        ----------
        diffs : Sequence[Any]
            多条 ``DiffRecord``（或同名字段 dataclass）；每条可对应多个场景。
        header_vars : Mapping | None
            抬头变量（report_no / report_date / inpatient_no 等）。
        hospital_id : str
            医院 ID；缺省 ``default``。
        """
        header_vars = dict(header_vars or {})
        # 兼容单 inpatient_no
        if "inpatient_no" not in header_vars and diffs:
            first = diffs[0]
            header_vars["inpatient_no"] = getattr(first, "inpatient_no", "（未提供）")

        ht = self._load_hospital_template(hospital_id)
        # 报告编号自动注入默认（若用户未提供）
        if "report_no" not in header_vars and ht.show_report_no:
            header_vars["report_no"] = f"{ht.report_no_prefix}-0000-0000"

        header = self.render_header(header_vars, hospital_id=hospital_id)
        blocks = [self.render_scenarios(d) for d in diffs]
        body = "\n\n".join(b for b in blocks if b).strip()
        footer = self.render_footer(header_vars, hospital_id=hospital_id)

        full = "\n\n".join(part for part in (header, body, footer) if part).strip()
        self._audit_or_raise(full, context="full-render")
        return full

    # -----------------------------------------------------------------------
    # 模板源（内联：抬头 / 落款）
    # -----------------------------------------------------------------------

    @staticmethod
    def _inline_header_template() -> Template:
        src = """{{ hospital_name }}
{{ department }} · {{ report_title }}
{% if show_report_no %}报告编号：{{ report_no_prefix }}-{{ report_no }}{% endif %}
生成日期：{{ report_date }}
涉及住院号：{{ inpatient_no }}"""
        return Environment(
            autoescape=False,
            keep_trailing_newline=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        ).from_string(src)

    @staticmethod
    def _inline_footer_template() -> Template:
        src = """{% if show_finish_separator %}{{ separator }}
{% endif %}本材料由 {{ hospital_name }} {{ department }} 出具，仅供内部申诉及与医保经办机构沟通使用。
{% if show_department_in_footer %}落款单位：{{ hospital_name }} {{ department }}
{% endif %}落款日期：{{ sign_date }}
如有疑问请联系：{{ department }}（{{ contact }}）"""
        return Environment(
            autoescape=False,
            keep_trailing_newline=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        ).from_string(src)

    # -----------------------------------------------------------------------
    # 事实陈述审计
    # -----------------------------------------------------------------------

    def _audit_or_raise(self, text: str, context: str = "") -> None:
        """渲染结果包含敏感词 → 抛 ``FactualSentenceError``."""
        if not self.auto_factual_check:
            return
        if contains_forbidden(text, words=self.forbidden_words):
            # 找出命中词（仅用于错误信息，不影响默认行为）
            hits = [w for w in self.forbidden_words if w in text]
            raise FactualSentenceError(
                f"渲染结果包含敏感词（context={context}，hits={hits}）；"
                f"违反事实陈述原则，请修正模板或数据。",
                hits=hits,
            )

    # -----------------------------------------------------------------------
    # 诊断辅助
    # -----------------------------------------------------------------------

    def diagnose(self, diff: Any) -> Dict[str, Any]:
        """返回 diff 命中的场景、敏感词命中数等诊断信息（不抛错）."""
        canonical = self._canonical_scenario(getattr(diff, "diff_type", "") or "MISSING")
        try:
            rendered = self.render_scenarios(diff)
            hit = False
            bad = []
        except FactualSentenceError as exc:
            rendered = ""
            hit = True
            bad = list(exc.hits)
        return {
            "canonical_scenario": canonical,
            "rendered_length": len(rendered),
            "forbidden_hit": hit,
            "forbidden_hits": bad,
        }


# ---------------------------------------------------------------------------
# 模块级便捷函数（默认模板目录）
# ---------------------------------------------------------------------------


_DEFAULT_RENDERER: Optional[TemplateRenderer] = None


def get_default_renderer() -> TemplateRenderer:
    """返回进程级单例 ``TemplateRenderer``（template_dir='config/templates'）."""
    global _DEFAULT_RENDERER
    if _DEFAULT_RENDERER is None:
        _DEFAULT_RENDERER = TemplateRenderer(template_dir="config/templates")
    return _DEFAULT_RENDERER


def reset_default_renderer() -> None:
    """重置进程级单例（仅供测试使用）."""
    global _DEFAULT_RENDERER
    _DEFAULT_RENDERER = None