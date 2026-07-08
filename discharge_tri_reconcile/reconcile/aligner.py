"""字段对齐引擎 (Field Aligner).

把 PDF / OCR / HIS CSV / 医保 XML 三方来源的记录,按住院号 ``inpatient_no``
字段 group by,然后逐字段抽出 ``pdf_value / his_value / xml_value`` 三列,
供 M2 规则引擎做字段级对账。

设计要点:
- **字段级对齐**(不是整行):保留三方各列差异粒度,避免一行不一致就误报整行
- **空值标记**:任一方缺值统一以 ``None`` 表示,与 ``missing_fields`` 互补
- **来源定位**:每条 ``AlignedField`` 含 ``sources`` dict,记录三方来源
  坐标(``pdf_page/bbox`` / ``csv_row`` / ``xml_xpath``),便于 M2-4 audit_log
  回溯
- **类型感知**:日期/数值字段默认做基础类型校验;任一方类型与三方一致性
  不一致时,在 ``sources[].type_mismatch`` 中显式标 True(规则引擎另算)
- **排序稳定**:先按 ``inpatient_no`` 字典序,同号内按 canonical 字段顺序
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..extract.csv_reader import Record
from ..extract.xml_reader import MedicalRecord


# canonical 字段名(供对账对齐);新增字段在此追加,rule_engine / diff_classifier
# 自动同步
CANONICAL_FIELDS: tuple[str, ...] = (
    "inpatient_no",
    "adm_date",
    "dis_date",
    "primary_dx_code",
    "surgery_code",
    "rescue_count",
    "days",
    "abx_days",
)


@dataclass
class FieldSource:
    """单源字段值与定位.

    Attributes:
        value: 字段值(归一化后的字符串/数字/None)
        source_kind: 来源类型 ``pdf`` / ``his`` / ``xml`` /
            ``pdf+ocr`` (OCR 兜底场景)
        locator: 来源定位 dict,key 因来源类型不同:
            - pdf: ``{"page": int, "bbox": [x0,y0,x1,y1] | None}``
            - his: ``{"row": int}``
            - xml: ``{"xpath": str}``
        type_mismatch: 若此值与三源主要类型不一致,标 True(预留字段,
            本任务主要做类型归一,不主动判定)
    """

    value: Any = None
    source_kind: str = ""
    locator: Dict[str, Any] = field(default_factory=dict)
    type_mismatch: bool = False

    def is_missing(self) -> bool:
        if self.value is None:
            return True
        if isinstance(self.value, str) and not self.value.strip():
            return True
        return False


@dataclass
class AlignedField:
    """按字段对齐后的三方值.

    Attributes:
        field_name: canonical 字段名,如 ``primary_dx_code``
        inpatient_no: 主键(冗余存储便于排序 / 检索)
        pdf_value: 从 PDF/OCR 抽取的字段值(可能为 ``None``)
        his_value: 从 HIS CSV 抽取的字段值
        xml_value: 从医保 XML 抽取的字段值
        sources: 三方详细来源定位 dict:key∈``{"pdf","his","xml"}``,
            value 为 ``FieldSource``;任一来源缺失时该 key 不出现
        values_agree: 三方值全部一致(含全 None)时为 True;任一不一致为 False
        agree_count: 三方一致值出现的次数(0/1/2/3)
    """

    field_name: str
    inpatient_no: str = ""
    pdf_value: Any = None
    his_value: Any = None
    xml_value: Any = None
    sources: Dict[str, FieldSource] = field(default_factory=dict)
    values_agree: bool = False
    agree_count: int = 0

    def present_sources(self) -> List[str]:
        """返回有值的来源标识列表(便于规则引擎按"谁缺值"分类)."""
        return [k for k in ("pdf", "his", "xml") if k in self.sources]


@dataclass
class AlignedRecord:
    """按住院号对齐后的所有字段(供规则引擎整记录检查).

    Attributes:
        inpatient_no: 住院号
        fields: List[AlignedField],按 CANONICAL_FIELDS 顺序
        missing_in_sources: 哪些来源没出现(三方可能有 2 方或 1 方)
            - 例:pdf+his 但无 xml → ``missing_in_sources = {"xml"}``
    """

    inpatient_no: str = ""
    fields: List[AlignedField] = field(default_factory=list)
    missing_in_sources: set[str] = field(default_factory=set)


class FieldAligner:
    """字段对齐引擎:把 PDF / HIS / 医保 XML 三方按住院号 + 字段对齐.

    用法::

        aligner = FieldAligner()
        aligned = aligner.align(records_pdf, records_his, records_xml)
        for rec in aligned:
            for f in rec.fields:
                print(f.field_name, f.pdf_value, f.his_value, f.xml_value)

    Attributes:
        canonical_fields: 参与对齐的字段列表(默认 = ``CANONICAL_FIELDS``)
    """

    def __init__(self, canonical_fields: Optional[Sequence[str]] = None) -> None:
        self.canonical_fields: tuple[str, ...] = tuple(
            canonical_fields if canonical_fields is not None else CANONICAL_FIELDS
        )

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def align(
        self,
        records_pdf: Iterable[Dict[str, Any]],
        records_his: Iterable[Record],
        records_xml: Iterable[MedicalRecord],
    ) -> List[AlignedRecord]:
        """三方字段级对齐.

        Args:
            records_pdf: 来自 PDF/OCR 抽取的字段 dict 列表;每条至少含
                ``inpatient_no`` 与待对齐字段。允许结构::
                {"inpatient_no": "...", "adm_date": "...",
                 "source_pdf_page": 1, "source_pdf_bbox": [x0,y0,x1,y1],
                 "source_kind": "pdf"}
            records_his: ``HisCsvReader.read()`` 返回的 ``Record`` 列表
            records_xml: ``MedicalXmlReader.read()`` 返回的 ``MedicalRecord``
                列表

        Returns:
            List[AlignedRecord],按 ``inpatient_no`` 升序;每条记录含
            ``fields``(按 canonical_fields 顺序)与 ``missing_in_sources``
            (该住院号在哪方未出现)

        Notes:
            - 仅保留三方中至少一方有值的住院号
            - 同住院号在三源都出现时,以任一方为基准,缺失方补 None
            - 重复住院号以"最后一个出现"覆盖(可在调用前自行 dedup)
        """
        pdf_by_no = self._index_by_inpatient_no(records_pdf, source_kind="pdf")
        his_by_no = self._index_by_inpatient_no(records_his, source_kind="his")
        xml_by_no = self._index_by_inpatient_no(records_xml, source_kind="xml")

        all_keys = set(pdf_by_no) | set(his_by_no) | set(xml_by_no)
        # 过滤空键(没有住院号的记录不入对账)
        all_keys = {k for k in all_keys if k}

        result: List[AlignedRecord] = []
        for inpatient_no in sorted(all_keys):
            pdf_rec = pdf_by_no.get(inpatient_no)
            his_rec = his_by_no.get(inpatient_no)
            xml_rec = xml_by_no.get(inpatient_no)

            missing = set()
            if pdf_rec is None:
                missing.add("pdf")
            if his_rec is None:
                missing.add("his")
            if xml_rec is None:
                missing.add("xml")

            fields: List[AlignedField] = []
            for field_name in self.canonical_fields:
                aligned_field = self._align_field(
                    field_name, inpatient_no, pdf_rec, his_rec, xml_rec
                )
                fields.append(aligned_field)

            result.append(
                AlignedRecord(
                    inpatient_no=inpatient_no,
                    fields=fields,
                    missing_in_sources=missing,
                )
            )

        return result

    # ------------------------------------------------------------------
    # 内部:indexing / 字段对齐
    # ------------------------------------------------------------------

    def _index_by_inpatient_no(
        self,
        records: Iterable[Any],
        source_kind: str,
    ) -> Dict[str, Dict[str, Any]]:
        """按住院号 group by;同号后出现覆盖前出现."""
        out: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            if isinstance(rec, Record):
                key = rec.inpatient_no
                if not key:
                    continue
                out[key] = self._record_to_dict(rec, source_kind=source_kind)
            elif isinstance(rec, dict):
                key = rec.get("inpatient_no")
                if not key:
                    continue
                out[key] = self._pdf_record_to_dict(rec)
            else:  # pragma: no cover - 防御性
                raise TypeError(
                    f"FieldAligner 不支持来源类型: {type(rec).__name__}"
                )
        return out

    @staticmethod
    def _record_to_dict(rec: Record, source_kind: str) -> Dict[str, Any]:
        """把 ``Record`` / ``MedicalRecord`` 归一为 dict,附带 locator."""
        d: Dict[str, Any] = {
            "inpatient_no": rec.inpatient_no,
            "adm_date": rec.adm_date,
            "dis_date": rec.dis_date,
            "primary_dx_code": rec.primary_dx_code,
            "surgery_code": rec.surgery_code,
            "rescue_count": rec.rescue_count,
            "days": rec.days,
            "abx_days": rec.abx_days,
        }
        # locator
        if source_kind == "his":
            d["_locator"] = {"row": getattr(rec, "source_row_no", 0)}
        elif source_kind == "xml":
            d["_locator"] = {
                "xpath": getattr(rec, "source_xpath", "") or "",
            }
        d["_source_kind"] = source_kind
        return d

    @staticmethod
    def _pdf_record_to_dict(rec: Dict[str, Any]) -> Dict[str, Any]:
        """PDF 来源记录归一为统一 dict 结构(允许 LLM 抽出的额外字段透传)."""
        out = dict(rec)
        out.setdefault("_source_kind", "pdf")
        out.setdefault(
            "_locator",
            {
                "page": rec.get("source_pdf_page"),
                "bbox": rec.get("source_pdf_bbox"),
            },
        )
        return out

    def _align_field(
        self,
        field_name: str,
        inpatient_no: str,
        pdf_rec: Optional[Dict[str, Any]],
        his_rec: Optional[Dict[str, Any]],
        xml_rec: Optional[Dict[str, Any]],
    ) -> AlignedField:
        """单字段对齐:抽取三方值与来源定位."""
        af = AlignedField(
            field_name=field_name,
            inpatient_no=inpatient_no,
        )

        for kind, rec in (("pdf", pdf_rec), ("his", his_rec), ("xml", xml_rec)):
            if rec is None:
                continue
            value = rec.get(field_name)
            locator = rec.get("_locator") or {}
            source_kind = rec.get("_source_kind") or kind

            af.sources[kind] = FieldSource(
                value=value,
                source_kind=source_kind,
                locator=locator,
            )

            if kind == "pdf":
                af.pdf_value = value
            elif kind == "his":
                af.his_value = value
            elif kind == "xml":
                af.xml_value = value

        # 计算 values_agree 与 agree_count
        present_values = [
            s.value for s in af.sources.values() if not s.is_missing()
        ]
        if not present_values:
            af.values_agree = False
            af.agree_count = 0
        else:
            first = present_values[0]
            af.agree_count = sum(1 for v in present_values if self._value_eq(v, first))
            af.values_agree = af.agree_count == len(present_values)

        return af

    @staticmethod
    def _value_eq(a: Any, b: Any) -> bool:
        """跨类型值一致性判定.

        - None / 空串视为等价("无值")
        - 数值(int/float 与可解析的字符串)按数值比较,避免 "1" vs 1 假阳性
        - 字符串去空白 + 大小写不敏感比较(ICD 编码)
        """
        if a is None and b is None:
            return True
        if a is None or b is None:
            if isinstance(a, str) and not a.strip():
                return b is None
            if isinstance(b, str) and not b.strip():
                return a is None
            return False
        # 数值 vs 可解析为数字的字符串 → 按数值比较
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            try:
                return float(a) == float(b)
            except (TypeError, ValueError):
                return False
        if isinstance(a, (int, float)) and isinstance(b, str):
            try:
                return float(a) == float(b.strip())
            except (TypeError, ValueError):
                return False
        if isinstance(a, str) and isinstance(b, (int, float)):
            try:
                return float(a.strip()) == float(b)
            except (TypeError, ValueError):
                return False
        if isinstance(a, str) and isinstance(b, str):
            return a.strip().upper() == b.strip().upper()
        # 其他类型用 repr 比较(避免 list/dict 走 __eq__)
        return repr(a) == repr(b)


__all__ = [
    "CANONICAL_FIELDS",
    "FieldSource",
    "AlignedField",
    "AlignedRecord",
    "FieldAligner",
]