"""医保平台 XML 解析器 (DRG/DIP 入组 + 扣款明细).

解析医保平台回传的标准结算 XML(参考 GB/T 38961 风格 + 各地市自定义变体),
输出与 ``csv_reader.Record`` 字段一致的结构,并附 DRG/DIP 入组信息与扣款明细.

设计要点:
- namespace 自动识别 + 去除前缀,支持多种 schema 变体
- 扣款明细按 (rule_id / rule_name / amount / reason) 结构化
- 必填字段缺失不阻断流水线,留给 M2 规则引擎标记 MISSING
- ``source_xpath`` 用于 audit_log 回溯 XML 来源节点
- ``Record.drg_group`` / ``dip_group`` / ``payment_standard`` / ``deduction_details``
  为医保平台特有字段,与 HIS 错位对账时供 M2 规则引擎比较
- 纯标准库:不依赖 lxml,Python 内置 ``xml.etree.ElementTree``
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

from .csv_reader import Record  # 复用同一 Record dataclass


logger = logging.getLogger(__name__)


# 默认的 XML schema 配置搜索目录(相对项目子目录)
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


class MedicalXmlConfigError(Exception):
    """医保 XML schema 配置错误(找不到 / 解析失败 / 字段缺失)."""


class MedicalXmlStructureError(Exception):
    """医保 XML 文件结构错误(空文件 / 根节点错乱 / 不可解析)."""


@dataclass
class DeductionItem:
    """单条扣款明细.

    Attributes:
        rule_id: 扣款规则标识(如 ``R001`` / ``DX-002``)
        rule_name: 扣款规则名称(人话)
        amount: 扣款金额(浮点;单位:元)
        reason: 扣款原因说明
        source_xpath: 来源节点 XPath(便于回溯)
    """

    rule_id: str = ""
    rule_name: str = ""
    amount: float = 0.0
    reason: str = ""
    source_xpath: str = ""


@dataclass
class MedicalRecord(Record):
    """医保平台单条结算记录(继承自 ``Record``,扩展 DRG/DIP 字段).

    Attributes:
        drg_group: DRG 入组结果(如 ``FR29``);未入组为 ``None``
        dip_group: DIP 入组结果(如 ``I50.900``);未入组为 ``None``
        payment_standard: 病组支付标准(浮点;单位:元)
        deduction_total: 扣款合计(浮点;单位:元)
        deduction_details: 扣款明细列表
        source_xpath: 记录根节点 XPath(便于回溯)
    """

    drg_group: Optional[str] = None
    dip_group: Optional[str] = None
    payment_standard: Optional[float] = None
    deduction_total: Optional[float] = None
    deduction_details: List[DeductionItem] = field(default_factory=list)
    source_xpath: str = ""


# 默认 XML schema 配置:GB/T 38961 风格 + 各地市常见变体
DEFAULT_XML_CONFIG: Dict[str, Any] = {
    # 记录根节点路径(相对 namespace 去除后的根):支持多种变体
    "record_paths": [
        ".//SettlementList/Settlement",
        ".//结算列表/结算记录",
        ".//settlement_list/settlement",
        ".//Records/Record",
        ".//records/record",
    ],
    # 字段名映射(多种命名风格都尝试)
    "field_aliases": {
        "inpatient_no": ["住院号", "InpatientNo", "inpatient_no", "ZYH", "zyh"],
        "adm_date": [
            "入院日期",
            "AdmissionDate",
            "AdmDate",
            "adm_date",
            "RYRQ",
            "ryrq",
        ],
        "dis_date": [
            "出院日期",
            "DischargeDate",
            "DisDate",
            "dis_date",
            "CYRQ",
            "cyrq",
        ],
        "primary_dx_code": [
            "主要诊断编码",
            "PrimaryDxCode",
            "PrimaryDx",
            "primary_dx_code",
            "ZYZD",
            "zyzd",
        ],
        "surgery_code": [
            "主要手术编码",
            "PrimarySurgeryCode",
            "SurgeryCode",
            "surgery_code",
            "SSBM",
            "ssbm",
        ],
        "rescue_count": ["抢救次数", "RescueCount", "rescue_count", "QJCS", "qjcs"],
        "days": ["住院天数", "InpatientDays", "Days", "days", "ZYTS", "zyts"],
        "abx_days": [
            "抗菌药物使用天数",
            "AntibioticDays",
            "AbxDays",
            "abx_days",
            "KJYSYYTS",
            "kjysyyts",
        ],
    },
    # DRG/DIP 字段名
    "drg_group_aliases": ["DRG入组", "DRGCode", "drg_group", "DRG"],
    "dip_group_aliases": ["DIP入组", "DIPCode", "dip_group", "DIP"],
    "payment_standard_aliases": ["支付标准", "PaymentStandard", "payment_standard"],
    # 扣款明细路径(相对记录根)
    "deduction_paths": [
        "./DeductionList/Deduction",
        "./扣款明细/扣款",
        "./Deductions/Deduction",
        "./deduction_list/deduction",
        "./deductions/deduction",
    ],
    "deduction_aliases": {
        "rule_id": ["规则ID", "RuleId", "rule_id", "GGID", "ggid"],
        "rule_name": ["规则名称", "RuleName", "rule_name", "GGMC", "ggmc"],
        "amount": ["扣款金额", "Amount", "amount", "KKJE", "kkje"],
        "reason": ["扣款原因", "Reason", "reason", "KKYY", "kkyy"],
    },
    # 日期格式(优先级从高到低)
    "date_formats": [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y%m%d",
        "%Y.%m.%d",
    ],
}


class MedicalXmlReader:
    """医保平台结算 XML 解析器.

    用法::

        reader = MedicalXmlReader("samples/case_001/medical.xml")
        records = reader.read()
        for r in records:
            print(r.inpatient_no, r.drg_group, len(r.deduction_details))

    Attributes:
        path: XML 文件路径
        config: 已加载的 XML schema 配置(供上层扩展 / debug)
    """

    def __init__(
        self,
        path: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"医保 XML 文件不存在: {self.path}")
        # 配置合并:用户配置 > 默认配置
        self.config: Dict[str, Any] = {
            k: list(v) if isinstance(v, list) else v
            for k, v in DEFAULT_XML_CONFIG.items()
        }
        if config:
            for k, v in config.items():
                self.config[k] = v
        self._root: Optional[ET.Element] = None
        self._namespace_strip_re = re.compile(r"\{[^}]+\}")

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def read(self) -> List[MedicalRecord]:
        """读取并归一化全部结算记录.

        Returns:
            List[MedicalRecord],逐条归一化结果;空文件 / 无记录返回 []。
        """
        self._root = self._parse_xml()
        record_nodes = self._find_record_nodes(self._root)
        if not record_nodes:
            logger.warning("医保 XML 未找到任何结算记录节点: %s", self.path)
            return []

        records: List[MedicalRecord] = []
        for idx, node in enumerate(record_nodes):
            try:
                record = self._normalize_record(node, idx)
            except Exception as exc:  # noqa: BLE001 - 单条失败不阻断流水线
                logger.warning(
                    "医保 XML 第 %d 条记录归一化失败: %s (xpath=%s)",
                    idx,
                    exc,
                    self._xpath_of(node),
                )
                continue
            records.append(record)
        return records

    # ------------------------------------------------------------------
    # 内部:解析 + 命名空间处理
    # ------------------------------------------------------------------

    def _parse_xml(self) -> ET.Element:
        """解析 XML,异常时抛出 ``MedicalXmlStructureError``.

        自动剥离所有 namespace 前缀,使后续 ``findall`` 可使用无前缀路径。
        """
        try:
            tree = ET.parse(self.path)
        except ET.ParseError as exc:
            raise MedicalXmlStructureError(
                f"医保 XML 解析失败: {exc} (path={self.path})"
            ) from exc
        except OSError as exc:
            raise MedicalXmlStructureError(
                f"医保 XML 文件不可读: {exc} (path={self.path})"
            ) from exc
        root = tree.getroot()
        if root is None:
            raise MedicalXmlStructureError(
                f"医保 XML 无根节点: {self.path}"
            )
        # 剥离 namespace 前缀,统一按本地名匹配
        self._strip_namespace(root)
        return root

    def _strip_namespace(self, element: ET.Element) -> None:
        """递归剥离 element 及其所有子节点的 namespace 前缀."""
        element.tag = self._local_name(element.tag)
        for child in element:
            self._strip_namespace(child)

    def _detect_namespace(self, root: ET.Element) -> str:
        """自动识别 XML namespace."""
        # root.tag 形如 "{http://example.com/ns}Root"
        match = self._namespace_strip_re.match(root.tag)
        if not match:
            return ""
        return root.tag[1 : match.end() - 1]

    def _local_name(self, tag: str) -> str:
        """去除 namespace 前缀,返回本地名."""
        return self._namespace_strip_re.sub("", tag)

    def _xpath_of(self, node: ET.Element) -> str:
        """计算节点的相对 XPath(便于 audit 回溯)."""
        return self._local_name(node.tag)

    def _find_record_nodes(self, root: ET.Element) -> List[ET.Element]:
        """根据配置的 record_paths 找到所有结算记录节点.

        策略:
        1. 逐个路径用 ``findall`` 匹配(支持 ``.//`` 与 ``./`` 前缀)
        2. 对每条路径,去除 ``.//`` 前缀后再试一次(处理 root 即路径首段的情况)
        3. 兜底:遍历整树,找含记录特征(如 ``InpatientNo`` / ``住院号``)的节点
        """
        paths: List[str] = list(self.config.get("record_paths") or [])
        for p in paths:
            for variant in (p, p.replace(".//", "./"), p.replace(".//", "")):
                try:
                    nodes = root.findall(variant)
                except ET.ParseError:
                    continue
                if nodes:
                    return nodes
        # 兜底 1:遍历整树,匹配已知记录标签本地名
        record_tags = {
            "settlement",
            "record",
            "settlementrecord",
            "结算记录",
            "settlement_record",
        }
        nodes = [
            node
            for node in root.iter()
            if self._local_name(node.tag).lower() in record_tags
        ]
        if nodes:
            return nodes
        # 兜底 2:含 inpatient_no 字段的节点视为记录
        result: List[ET.Element] = []
        for node in root.iter():
            if self._first_text_by_aliases(node, "inpatient_no"):
                result.append(node)
        return result

    # ------------------------------------------------------------------
    # 内部:记录归一化
    # ------------------------------------------------------------------

    def _normalize_record(self, node: ET.Element, idx: int) -> MedicalRecord:
        """单条记录 → MedicalRecord."""
        # 字段抽取(按 alias 列表顺序尝试)
        fields = {
            "inpatient_no": self._first_text_by_aliases(node, "inpatient_no"),
            "adm_date": self._first_text_by_aliases(node, "adm_date"),
            "dis_date": self._first_text_by_aliases(node, "dis_date"),
            "primary_dx_code": self._first_text_by_aliases(node, "primary_dx_code"),
            "surgery_code": self._first_text_by_aliases(node, "surgery_code"),
            "rescue_count": self._parse_int(self._first_text_by_aliases(node, "rescue_count")),
            "days": self._parse_int(self._first_text_by_aliases(node, "days")),
            "abx_days": self._parse_int(self._first_text_by_aliases(node, "abx_days")),
        }

        # 日期归一化
        if fields["adm_date"]:
            fields["adm_date"] = self._parse_date(fields["adm_date"])
        if fields["dis_date"]:
            fields["dis_date"] = self._parse_date(fields["dis_date"])

        # 必填字段缺失判定(inpatient_no 必填;其他允许 None)
        missing: List[str] = []
        if not fields["inpatient_no"]:
            missing.append("inpatient_no")

        # DRG / DIP / 支付标准
        drg_group = self._first_text_by_aliases_root(node, "drg_group_aliases") or None
        dip_group = self._first_text_by_aliases_root(node, "dip_group_aliases") or None
        payment_standard = self._parse_float(
            self._first_text_by_aliases_root(node, "payment_standard_aliases")
        )

        # 扣款明细
        deduction_details = self._parse_deduction_details(node)

        # 扣款合计(优先用 XML 中 explicit 提供的 deduction_total)
        deduction_total = None
        explicit_total_text = self._find_text_by_aliases(
            node,
            ["扣款合计", "DeductionTotal", "deduction_total", "KKHJ", "kkhj"],
        )
        if explicit_total_text:
            deduction_total = self._parse_float(explicit_total_text)
        elif deduction_details:
            deduction_total = sum(d.amount for d in deduction_details)

        # 记录根 XPath(便于 audit 回溯)
        source_xpath = self._xpath_of(node)

        return MedicalRecord(
            inpatient_no=fields["inpatient_no"] or None,
            adm_date=fields["adm_date"],
            dis_date=fields["dis_date"],
            primary_dx_code=fields["primary_dx_code"] or None,
            surgery_code=fields["surgery_code"] or None,
            rescue_count=fields["rescue_count"],
            days=fields["days"],
            abx_days=fields["abx_days"],
            source_row_no=idx + 1,
            source_vendor="medical_xml",
            missing_fields=missing,
            raw={
                k: ("" if v is None else str(v))
                for k, v in fields.items()
            },
            drg_group=drg_group,
            dip_group=dip_group,
            payment_standard=payment_standard,
            deduction_total=deduction_total,
            deduction_details=deduction_details,
            source_xpath=source_xpath,
        )

    def _first_text_by_aliases(self, node: ET.Element, field_key: str) -> Optional[str]:
        """根据字段别名列表,在节点下查找第一个非空文本."""
        aliases: List[str] = list(
            (self.config.get("field_aliases") or {}).get(field_key, [])
        )
        return self._find_text_by_aliases(node, aliases)

    def _first_text_by_aliases_root(
        self, node: ET.Element, config_key: str
    ) -> Optional[str]:
        """从顶层 config_key 取别名列表(非嵌套字典)."""
        aliases: List[str] = list(self.config.get(config_key) or [])
        return self._find_text_by_aliases(node, aliases)

    def _find_text_by_aliases(
        self, node: ET.Element, aliases: List[str]
    ) -> Optional[str]:
        """在节点下递归查找匹配别名的子节点文本.

        策略:
        1. 直接子节点(优先级最高,本地名匹配)
        2. 属性(以 ``@alias`` 形式匹配;非默认,可禁用)
        """
        if not aliases:
            return None
        alias_set = {a.strip() for a in aliases if a and a.strip()}

        # 1. 直接子节点:本地名匹配
        for child in node:
            local = self._local_name(child.tag)
            if local in alias_set:
                text = (child.text or "").strip()
                if text:
                    return text
        # 2. 递归(下钻一层,避免过深导致误命中)
        for child in node:
            for grand in child:
                local = self._local_name(grand.tag)
                if local in alias_set:
                    text = (grand.text or "").strip()
                    if text:
                        return text
        # 3. 属性
        for attr_name, attr_value in node.attrib.items():
            local_attr = self._local_name(attr_name)
            if local_attr in alias_set:
                if attr_value and attr_value.strip():
                    return attr_value.strip()
        return None

    def _parse_deduction_details(self, node: ET.Element) -> List[DeductionItem]:
        """按 deduction_paths 找到扣款明细节点列表,逐条结构化."""
        paths: List[str] = self.config.get("deduction_paths") or []
        ded_nodes: List[ET.Element] = []
        for p in paths:
            try:
                ded_nodes = node.findall(p)
            except ET.ParseError:
                continue
            if ded_nodes:
                break
        if not ded_nodes:
            return []

        items: List[DeductionItem] = []
        for ded_node in ded_nodes:
            item = self._normalize_deduction(ded_node)
            if item.rule_id or item.rule_name or item.amount:
                items.append(item)
        return items

    def _normalize_deduction(self, node: ET.Element) -> DeductionItem:
        """单条扣款 → DeductionItem."""
        aliases_map: Dict[str, List[str]] = dict(
            self.config.get("deduction_aliases") or {}
        )
        rule_id = self._find_text_by_aliases(node, aliases_map.get("rule_id", [])) or ""
        rule_name = self._find_text_by_aliases(node, aliases_map.get("rule_name", [])) or ""
        amount_text = self._find_text_by_aliases(node, aliases_map.get("amount", []))
        amount = self._parse_float(amount_text)
        reason = self._find_text_by_aliases(node, aliases_map.get("reason", [])) or ""

        return DeductionItem(
            rule_id=rule_id,
            rule_name=rule_name,
            amount=amount or 0.0,
            reason=reason,
            source_xpath=self._xpath_of(node),
        )

    # ------------------------------------------------------------------
    # 内部:类型转换
    # ------------------------------------------------------------------

    def _parse_date(self, raw: str) -> Optional[str]:
        """按 date_formats 顺序尝试解析;成功返回 ``YYYY-MM-DD``."""
        text = (raw or "").strip()
        if not text:
            return None
        formats: List[str] = list(self.config.get("date_formats") or [])
        normalized = text.replace("/", "-").replace(".", "-")
        for fmt in formats:
            try:
                return datetime.strptime(normalized, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        # 兜底:8 位紧凑数字
        try:
            if len(text) == 8 and text.isdigit():
                return datetime.strptime(text, "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            pass
        logger.warning("医保 XML 日期解析失败: %r (formats=%s)", raw, formats)
        return None

    @staticmethod
    def _parse_int(raw: Optional[str]) -> Optional[int]:
        """解析整数;容错(去千分位 / 全角数字 / 空值)."""
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        text = text.replace(",", "").replace("，", "").replace(" ", "")
        try:
            return int(float(text))
        except ValueError:
            logger.warning("医保 XML 整数解析失败: %r", raw)
            return None

    @staticmethod
    def _parse_float(raw: Optional[str]) -> Optional[float]:
        """解析浮点金额;容错."""
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        text = text.replace(",", "").replace("，", "").replace(" ", "").replace("¥", "")
        try:
            return float(text)
        except ValueError:
            logger.warning("医保 XML 浮点解析失败: %r", raw)
            return None


__all__ = [
    "MedicalXmlReader",
    "MedicalXmlConfigError",
    "MedicalXmlStructureError",
    "MedicalRecord",
    "DeductionItem",
    "DEFAULT_CONFIG_DIR",
    "DEFAULT_XML_CONFIG",
]