"""tests/extract/test_xml_reader.py

覆盖 MedicalXmlReader 的多场景解析能力:
1. namespace 形式 (含 namespace 与无 namespace)
2. 中文标签 (GB/T 38961 风格)
3. 拼音标签 (英文 PascalCase 风格)
4. DRG/DIP 入组结果 + 扣款明细
5. 多条扣款合计计算
6. 必填字段缺失 (inpatient_no 缺失 → missing_fields)
7. 日期格式兼容 (YYYY-MM-DD / YYYY/MM/DD / YYYYMMDD)
8. 错误路径 (文件不存在 / 损坏 XML / 无记录节点)

注意:占位符形如 ``&lt;EXAMPLE_INP_NO_001&gt;`` 在 XML 中是合法的文本
内容(经实体引用转义);写入文本字段后,XML 解析会还原为 ``<...>``,
便于 spec 要求的「不写真实批号/住院号/患者化名」表述边界。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from discharge_tri_reconcile.extract.xml_reader import (
    DEFAULT_XML_CONFIG,
    DeductionItem,
    MedicalRecord,
    MedicalXmlReader,
    MedicalXmlStructureError,
)


# XML 转义辅助:把 ``<EXAMPLE_XXX>`` 转成 ``&lt;EXAMPLE_XXX&gt;``
def _x(text: str) -> str:
    return text.replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Fixtures: 多种 XML schema 变体
# ---------------------------------------------------------------------------


XML_NAMESPACE = 'xmlns="http://example.com/medical/settlement/2024"'


@pytest.fixture(scope="module")
def xml_with_namespace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """带 namespace 的 XML(常见于医保平台导出)."""
    out = tmp_path_factory.mktemp("xml_ns") / "medical_ns.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<Root {XML_NAMESPACE}>
  <SettlementList>
    <Settlement>
      <住院号>{_x("<EXAMPLE_INP_NO_001>")}</住院号>
      <入院日期>2024-09-01</入院日期>
      <出院日期>2024-09-10</出院日期>
      <主要诊断编码>I50.9</主要诊断编码>
      <主要手术编码>39.61</主要手术编码>
      <抢救次数>1</抢救次数>
      <住院天数>9</住院天数>
      <抗菌药物使用天数>5</抗菌药物使用天数>
      <DRG入组>FR29</DRG入组>
      <DIP入组>I50.900</DIP入组>
      <支付标准>12500.50</支付标准>
      <DeductionList>
        <Deduction>
          <规则ID>R001</规则ID>
          <规则名称>超量用药</规则名称>
          <扣款金额>300.00</扣款金额>
          <扣款原因>抗菌药物使用天数超出 DRG 标准</扣款原因>
        </Deduction>
        <Deduction>
          <规则ID>R002</规则ID>
          <规则名称>材料超限</规则名称>
          <扣款金额>120.50</扣款金额>
          <扣款原因>高值耗材使用超出医保目录限制</扣款原因>
        </Deduction>
      </DeductionList>
    </Settlement>
  </SettlementList>
</Root>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_no_namespace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """无 namespace 的 XML(常见于老版本医保导出)."""
    out = tmp_path_factory.mktemp("xml_no_ns") / "medical_no_ns.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_002>")}</InpatientNo>
    <AdmissionDate>2024/09/02</AdmissionDate>
    <DischargeDate>2024/09/11</DischargeDate>
    <PrimaryDxCode>J18.9</PrimaryDxCode>
    <PrimarySurgeryCode></PrimarySurgeryCode>
    <RescueCount>0</RescueCount>
    <InpatientDays>9</InpatientDays>
    <AntibioticDays>7</AntibioticDays>
    <DRGCode>FR39</DRGCode>
    <DIPCode>J18.900</DIPCode>
    <PaymentStandard>9800.00</PaymentStandard>
    <Deductions>
      <Deduction>
        <RuleId>R010</RuleId>
        <RuleName>病案首页不规范</RuleName>
        <Amount>150.00</Amount>
        <Reason>病案首页缺项</Reason>
      </Deduction>
    </Deductions>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_missing_inpatient_no(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """inpatient_no 缺失的 XML."""
    out = tmp_path_factory.mktemp("xml_missing") / "medical_missing.xml"
    out.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo></InpatientNo>
    <AdmissionDate>20240901</AdmissionDate>
    <DischargeDate>20240901</DischargeDate>
    <PrimaryDxCode>K35.8</PrimaryDxCode>
    <RescueCount>0</RescueCount>
    <InpatientDays>0</InpatientDays>
    <AntibioticDays>0</AntibioticDays>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_no_drg_dip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """无 DRG/DIP 入组结果(诊断未编码命中)."""
    out = tmp_path_factory.mktemp("xml_no_grp") / "medical_no_grp.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_003>")}</InpatientNo>
    <AdmissionDate>2024-08-15</AdmissionDate>
    <DischargeDate>2024-08-15</DischargeDate>
    <PrimaryDxCode>I10</PrimaryDxCode>
    <RescueCount>0</RescueCount>
    <InpatientDays>0</InpatientDays>
    <AntibioticDays>0</AntibioticDays>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_multiple_records(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """多条结算记录的 XML."""
    out = tmp_path_factory.mktemp("xml_multi") / "medical_multi.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_M01>")}</InpatientNo>
    <AdmissionDate>2024-09-01</AdmissionDate>
    <DischargeDate>2024-09-10</DischargeDate>
    <PrimaryDxCode>I50.9</PrimaryDxCode>
    <RescueCount>1</RescueCount>
    <InpatientDays>9</InpatientDays>
    <AntibioticDays>5</AntibioticDays>
  </settlement>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_M02>")}</InpatientNo>
    <AdmissionDate>2024-09-02</AdmissionDate>
    <DischargeDate>2024-09-11</DischargeDate>
    <PrimaryDxCode>J18.9</PrimaryDxCode>
    <RescueCount>0</RescueCount>
    <InpatientDays>9</InpatientDays>
    <AntibioticDays>7</AntibioticDays>
  </settlement>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_M03>")}</InpatientNo>
    <AdmissionDate>2024-08-15</AdmissionDate>
    <DischargeDate>2024-08-15</DischargeDate>
    <PrimaryDxCode>I10</PrimaryDxCode>
    <RescueCount>0</RescueCount>
    <InpatientDays>0</InpatientDays>
    <AntibioticDays>0</AntibioticDays>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_deduction_with_total(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """扣款明细 + explicit deduction_total 的 XML(测试扣款合计优先级)."""
    out = tmp_path_factory.mktemp("xml_total") / "medical_total.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_INP_NO_T01>")}</InpatientNo>
    <AdmissionDate>2024-09-01</AdmissionDate>
    <DischargeDate>2024-09-10</DischargeDate>
    <PrimaryDxCode>I50.9</PrimaryDxCode>
    <RescueCount>1</RescueCount>
    <InpatientDays>9</InpatientDays>
    <AntibioticDays>5</AntibioticDays>
    <扣款合计>500.00</扣款合计>
    <DeductionList>
      <Deduction>
        <规则ID>R001</规则ID>
        <规则名称>超量用药</规则名称>
        <扣款金额>300.00</扣款金额>
        <扣款原因>超量</扣款原因>
      </Deduction>
      <Deduction>
        <规则ID>R002</规则ID>
        <规则名称>材料超限</规则名称>
        <扣款金额>120.00</扣款金额>
        <扣款原因>超限</扣款原因>
      </Deduction>
    </DeductionList>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_no_record_nodes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """无记录节点的 XML(返回空列表)."""
    out = tmp_path_factory.mktemp("xml_empty") / "medical_empty.xml"
    out.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<root>
  <Header>
    <Title>医保结算回执(空)</Title>
  </Header>
</root>
""",
        encoding="utf-8",
    )
    return out


@pytest.fixture(scope="module")
def xml_corrupted(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """损坏的 XML."""
    out = tmp_path_factory.mktemp("xml_corrupt") / "medical_corrupt.xml"
    out.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<root>
  <settlement>
    <InpatientNo>test
  </settlement>
</WRONG_CLOSE>
""",
        encoding="utf-8",
    )
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_xml_with_namespace(xml_with_namespace: Path) -> None:
    """带 namespace 的 XML 解析 + DRG/DIP + 扣款明细."""
    reader = MedicalXmlReader(xml_with_namespace)
    records: List[MedicalRecord] = reader.read()
    assert len(records) == 1
    r = records[0]

    # 字段对齐(占位符解析后还原为 <...>)
    assert r.inpatient_no == "<EXAMPLE_INP_NO_001>"
    assert r.adm_date == "2024-09-01"
    assert r.dis_date == "2024-09-10"
    assert r.primary_dx_code == "I50.9"
    assert r.surgery_code == "39.61"
    assert r.rescue_count == 1
    assert r.days == 9
    assert r.abx_days == 5

    # DRG/DIP 入组
    assert r.drg_group == "FR29"
    assert r.dip_group == "I50.900"
    assert r.payment_standard == pytest.approx(12500.50, abs=0.01)

    # 扣款明细
    assert len(r.deduction_details) == 2
    assert r.deduction_details[0].rule_id == "R001"
    assert r.deduction_details[0].rule_name == "超量用药"
    assert r.deduction_details[0].amount == pytest.approx(300.00, abs=0.01)
    assert r.deduction_details[1].rule_id == "R002"

    # 扣款合计(自动从明细汇总)
    assert r.deduction_total == pytest.approx(420.50, abs=0.01)

    # missing / vendor
    assert r.missing_fields == []
    assert r.source_vendor == "medical_xml"
    assert r.source_xpath == "Settlement"
    assert r.source_row_no == 1


def test_xml_no_namespace(xml_no_namespace: Path) -> None:
    """无 namespace 的 XML 解析(英文 PascalCase 别名匹配)."""
    reader = MedicalXmlReader(xml_no_namespace)
    records = reader.read()
    assert len(records) == 1
    r = records[0]

    assert r.inpatient_no == "<EXAMPLE_INP_NO_002>"
    assert r.adm_date == "2024-09-02"  # YYYY/MM/DD → 归一化为 YYYY-MM-DD
    assert r.dis_date == "2024-09-11"
    assert r.primary_dx_code == "J18.9"
    assert r.surgery_code is None  # 空字段
    assert r.rescue_count == 0
    assert r.days == 9
    assert r.abx_days == 7

    # DRG/DIP 入组
    assert r.drg_group == "FR39"
    assert r.dip_group == "J18.900"
    assert r.payment_standard == pytest.approx(9800.00, abs=0.01)

    # 扣款明细
    assert len(r.deduction_details) == 1
    assert r.deduction_details[0].rule_id == "R010"
    assert r.deduction_details[0].amount == pytest.approx(150.00, abs=0.01)


def test_xml_missing_inpatient_no(xml_missing_inpatient_no: Path) -> None:
    """inpatient_no 缺失标 MISSING."""
    reader = MedicalXmlReader(xml_missing_inpatient_no)
    records = reader.read()
    assert len(records) == 1
    r = records[0]

    assert r.inpatient_no is None
    assert "inpatient_no" in r.missing_fields
    # YYYYMMDD 紧凑日期
    assert r.adm_date == "2024-09-01"
    assert r.dis_date == "2024-09-01"
    assert r.days == 0  # 同日出入院


def test_xml_no_drg_dip(xml_no_drg_dip: Path) -> None:
    """无 DRG/DIP 入组结果."""
    reader = MedicalXmlReader(xml_no_drg_dip)
    records = reader.read()
    assert len(records) == 1
    r = records[0]

    assert r.drg_group is None
    assert r.dip_group is None
    assert r.payment_standard is None
    assert r.deduction_total is None
    assert r.deduction_details == []


def test_xml_multiple_records(xml_multiple_records: Path) -> None:
    """多条结算记录解析 + source_row_no 1-based."""
    reader = MedicalXmlReader(xml_multiple_records)
    records = reader.read()
    assert len(records) == 3

    assert records[0].inpatient_no == "<EXAMPLE_INP_NO_M01>"
    assert records[0].source_row_no == 1
    assert records[1].inpatient_no == "<EXAMPLE_INP_NO_M02>"
    assert records[1].source_row_no == 2
    assert records[2].inpatient_no == "<EXAMPLE_INP_NO_M03>"
    assert records[2].source_row_no == 3
    assert records[2].days == 0  # 同日出入院


def test_xml_deduction_total_explicit(xml_deduction_with_total: Path) -> None:
    """explicit deduction_total 优先级 > 自动汇总."""
    reader = MedicalXmlReader(xml_deduction_with_total)
    records = reader.read()
    assert len(records) == 1
    r = records[0]

    # 明细合计应为 300 + 120 = 420,但 XML 显式给出 500
    assert len(r.deduction_details) == 2
    assert r.deduction_details[0].amount == pytest.approx(300.00, abs=0.01)
    assert r.deduction_details[1].amount == pytest.approx(120.00, abs=0.01)
    # explicit 优先
    assert r.deduction_total == pytest.approx(500.00, abs=0.01)


def test_xml_empty_no_records(xml_no_record_nodes: Path) -> None:
    """无记录节点时返回空列表(不抛异常)."""
    reader = MedicalXmlReader(xml_no_record_nodes)
    records = reader.read()
    assert records == []


def test_xml_file_not_found(tmp_path: Path) -> None:
    """文件不存在 → FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        MedicalXmlReader(tmp_path / "nonexistent.xml")


def test_xml_corrupted(xml_corrupted: Path) -> None:
    """损坏 XML → MedicalXmlStructureError."""
    reader = MedicalXmlReader(xml_corrupted)
    with pytest.raises(MedicalXmlStructureError):
        reader.read()


def test_xml_custom_config_override(xml_with_namespace: Path) -> None:
    """用户传入 config 覆盖默认 record_paths."""
    # 把 record_paths 改为不存在路径,回退到遍历整树
    custom = {
        "record_paths": [".//NonExistent/Path"],
    }
    reader = MedicalXmlReader(xml_with_namespace, config=custom)
    records = reader.read()
    # 遍历整树兜底:仍然能拿到 1 条 settlement
    assert len(records) == 1
    assert records[0].inpatient_no == "<EXAMPLE_INP_NO_001>"


def test_xml_field_type_compatibility_with_csv() -> None:
    """MedicalRecord 与 csv_reader.Record 字段集合一致(M2 对账可直接复用)."""
    from discharge_tri_reconcile.extract.csv_reader import Record

    # MedicalRecord 是 Record 的子类,字段兼容
    mr = MedicalRecord(inpatient_no="<EXAMPLE_X>")
    assert isinstance(mr, Record)
    # 共有字段
    for field in (
        "inpatient_no",
        "adm_date",
        "dis_date",
        "primary_dx_code",
        "surgery_code",
        "rescue_count",
        "days",
        "abx_days",
        "source_row_no",
        "source_vendor",
        "missing_fields",
        "raw",
    ):
        assert hasattr(mr, field), f"MedicalRecord 缺字段: {field}"


def test_deduction_item_dataclass() -> None:
    """DeductionItem 数据类默认值."""
    d = DeductionItem()
    assert d.rule_id == ""
    assert d.rule_name == ""
    assert d.amount == 0.0
    assert d.reason == ""
    assert d.source_xpath == ""

    d2 = DeductionItem(rule_id="R001", rule_name="测试", amount=100.5, reason="原因")
    assert d2.amount == pytest.approx(100.5, abs=0.01)


def test_default_xml_config_has_required_keys() -> None:
    """默认配置含必要 key."""
    for key in (
        "record_paths",
        "field_aliases",
        "drg_group_aliases",
        "dip_group_aliases",
        "payment_standard_aliases",
        "deduction_paths",
        "deduction_aliases",
        "date_formats",
    ):
        assert key in DEFAULT_XML_CONFIG, f"DEFAULT_XML_CONFIG 缺 {key}"


def test_xml_thousands_separator() -> None:
    """扣款金额含千分位 / 全角 / 货币符号解析."""
    import tempfile

    out = Path(tempfile.mkdtemp()) / "medical_money.xml"
    out.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>{_x("<EXAMPLE_MONEY>")}</InpatientNo>
    <AdmissionDate>2024-09-01</AdmissionDate>
    <DischargeDate>2024-09-10</DischargeDate>
    <PaymentStandard>12,500.50</PaymentStandard>
    <Deductions>
      <Deduction>
        <RuleId>R001</RuleId>
        <Amount>¥1,200.00</Amount>
      </Deduction>
    </Deductions>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    reader = MedicalXmlReader(out)
    records = reader.read()
    assert len(records) == 1
    assert records[0].payment_standard == pytest.approx(12500.50, abs=0.01)
    assert records[0].deduction_details[0].amount == pytest.approx(1200.00, abs=0.01)


def test_xml_deduction_empty_subelements_filtered(tmp_path: Path) -> None:
    """空扣款节点(全空)被过滤,不计入 deduction_details."""
    out = tmp_path / "medical_empty_ded.xml"
    out.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<settlement_list>
  <settlement>
    <InpatientNo>PLACEHOLDER_A</InpatientNo>
    <AdmissionDate>2024-09-01</AdmissionDate>
    <DischargeDate>2024-09-10</DischargeDate>
    <Deductions>
      <Deduction>
        <RuleId></RuleId>
        <Amount></Amount>
      </Deduction>
      <Deduction>
        <RuleId>R001</RuleId>
        <Amount>100</Amount>
      </Deduction>
    </Deductions>
  </settlement>
</settlement_list>
""",
        encoding="utf-8",
    )
    reader = MedicalXmlReader(out)
    records = reader.read()
    assert len(records) == 1
    # 空扣款节点被过滤,只剩 1 条
    assert len(records[0].deduction_details) == 1
    assert records[0].deduction_details[0].rule_id == "R001"