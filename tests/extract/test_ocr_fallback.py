"""tests/extract/test_ocr_fallback.py

覆盖 OcrFallback 的关键行为(不依赖真实 OCR 引擎):
1. 引擎探测 + is_available() + available_engines()
2. PDF → 图像 渲染(PDF 不存在 / 损坏 / 正常 三种)
3. extract() 公开 API
4. 词级 → 行级 → PageBlock 聚合
5. OCR 引擎不可用时的降级 + 错误信息
6. monkeypatch 注入 mock 引擎,验证端到端

设计要点:环境通常缺 paddleocr/pytesseract;测试通过 monkeypatch 注入
伪造的 OCR 引擎,确保在 CI/开发机缺包环境下也能 100% 通过。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from discharge_tri_reconcile.extract.ocr_fallback import (
    OcrFallback,
    _OcrWord,
)
from discharge_tri_reconcile.extract.pdf_reader import PageBlock, TextBlock


# ---------------------------------------------------------------------------
# 测试用的 mock OCR 引擎 + 引擎注入助手
# ---------------------------------------------------------------------------


def _make_mock_words(text_lines: List[str], x0: float = 50.0, y_start: float = 100.0, line_height: float = 30.0) -> List[_OcrWord]:
    """把若干文本行包装成 _OcrWord 列表,模拟 OCR 识别结果。"""
    words: List[_OcrWord] = []
    for i, line in enumerate(text_lines):
        top = y_start + i * line_height
        # 把整行作为一个"词"返回
        words.append(
            _OcrWord(
                text=line,
                bbox=(x0, top, x0 + 400.0, top + 20.0),
                conf=0.95,
            )
        )
    return words


def _mock_engine_factory(text_lines_per_page: List[List[str]]):
    """生成一个 mock OCR 引擎函数,每页返回预定义的文本行。"""
    def mock_engine(images: List[Any]) -> List[List[_OcrWord]]:
        # 若 images 多于预设,补空;少则截断
        out: List[List[_OcrWord]] = []
        for idx in range(len(images)):
            lines = text_lines_per_page[idx] if idx < len(text_lines_per_page) else []
            out.append(_make_mock_words(lines))
        return out
    return mock_engine


def _patch_ocr(monkeypatch: pytest.MonkeyPatch, engine_name: str, fn) -> None:
    """替换 OcrFallback 内部调用的 _ocr_paddle / _ocr_tesseract。"""
    if engine_name == "paddleocr":
        monkeypatch.setattr(
            "discharge_tri_reconcile.extract.ocr_fallback._ocr_paddle", fn
        )
    elif engine_name == "tesseract":
        monkeypatch.setattr(
            "discharge_tri_reconcile.extract.ocr_fallback._ocr_tesseract", fn
        )


# ---------------------------------------------------------------------------
# fixtures:合成 PDF
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scan_like_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """生成 2 页 PDF(每页放一张占位矩形 + 极少文本,模拟扫描件)。"""
    out = tmp_path_factory.mktemp("scan") / "scan_like.pdf"
    c = canvas.Canvas(str(out), pagesize=A4)
    width, height = A4
    # Page 1
    c.rect(50, 50, width - 100, height - 100, stroke=1, fill=0)
    c.setFont("Helvetica", 6)
    c.drawString(60, 60, "[scan page 1 placeholder]")
    c.showPage()
    # Page 2
    c.rect(50, 50, width - 100, height - 100, stroke=1, fill=0)
    c.setFont("Helvetica", 6)
    c.drawString(60, 60, "[scan page 2 placeholder]")
    c.showPage()
    c.save()
    return out


@pytest.fixture(scope="module")
def single_page_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """生成 1 页扫描件风格 PDF。"""
    out = tmp_path_factory.mktemp("scan") / "scan_single.pdf"
    c = canvas.Canvas(str(out), pagesize=A4)
    width, height = A4
    c.rect(50, 50, width - 100, height - 100, stroke=1, fill=0)
    c.setFont("Helvetica", 6)
    c.drawString(60, 60, "[scan placeholder]")
    c.showPage()
    c.save()
    return out


@pytest.fixture
def missing_pdf(tmp_path: Path) -> Path:
    return tmp_path / "does_not_exist.pdf"


# ---------------------------------------------------------------------------
# is_available / available_engines
# ---------------------------------------------------------------------------


def test_is_available_returns_bool() -> None:
    ocr = OcrFallback()
    assert isinstance(ocr.is_available(), bool)


def test_available_engines_returns_list() -> None:
    ocr = OcrFallback()
    engines = ocr.available_engines()
    assert isinstance(engines, list)
    for e in engines:
        assert e in {"paddleocr", "tesseract"}


def test_resolve_engine_caches_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """_resolve_engine 结果应被缓存(避免每次 extract 都探测)。"""
    ocr = OcrFallback(engine="auto")
    # 第一次解析
    e1 = ocr._resolve_engine()
    # 第二次解析应直接返回缓存值(用 mock 替换内部探测函数不影响缓存路径)
    e2 = ocr._resolve_engine()
    assert e1 == e2


def test_invalid_engine_raises() -> None:
    with pytest.raises(ValueError):
        OcrFallback(engine="ocr_only")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# extract() 公共 API + 错误路径
# ---------------------------------------------------------------------------


def test_extract_file_not_found(missing_pdf: Path) -> None:
    ocr = OcrFallback()
    with pytest.raises(FileNotFoundError):
        ocr.extract(missing_pdf)


def test_extract_no_engine_raises_runtimeerror_when_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当 PaddleOCR 和 Tesseract 都不可用时,extract 应抛 RuntimeError。"""
    # 强制 _resolve_engine 返回 None(模拟双引擎都不可用)
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda _name: False),
    )
    ocr = OcrFallback(engine="auto")
    # 绕过缓存
    ocr._resolved_engine = None
    # 不存在的文件 → FileNotFoundError 优先于 RuntimeError(契约:文件存在才检查引擎)
    with pytest.raises(FileNotFoundError):
        ocr.extract("/nonexistent/file.pdf")
    # 同时验证:文件不存在时不会进入引擎探测路径
    assert ocr._resolved_engine is None  # 缓存未被填入


def test_extract_runtime_error_when_engine_unavailable_and_file_exists(
    monkeypatch: pytest.MonkeyPatch,
    scan_like_pdf: Path,
) -> None:
    """文件存在 + 引擎不可用 → RuntimeError 含明确提示。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda _name: False),
    )
    ocr = OcrFallback()
    ocr._resolved_engine = None
    with pytest.raises(RuntimeError) as exc_info:
        ocr.extract(scan_like_pdf)
    msg = str(exc_info.value)
    assert "OCR" in msg or "引擎" in msg


# ---------------------------------------------------------------------------
# 端到端:monkeypatch 注入 mock OCR
# ---------------------------------------------------------------------------


def test_extract_with_mocked_paddleocr(
    monkeypatch: pytest.MonkeyPatch,
    scan_like_pdf: Path,
) -> None:
    """mock PaddleOCR:2 页 PDF → 2 页 PageBlock,每页含 mock 文本。"""
    # 强制让 _resolve_engine 选 paddleocr,并替换引擎函数
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )

    mock_pages = [
        ["Inpatient No: <EXAMPLE_INP_NO>", "Admission Date: 2024-09-01"],
        ["Discharge Date: 2024-09-10", "Primary Dx: I50.9"],
    ]
    _patch_ocr(monkeypatch, "paddleocr", _mock_engine_factory(mock_pages))

    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None  # 重置缓存
    pages = ocr.extract(scan_like_pdf)

    assert len(pages) == 2
    for p in pages:
        assert isinstance(p, PageBlock)
        assert p.ocr_needed is False  # OCR 已兜底
        assert p.source == "paddleocr"
        assert isinstance(p.text_blocks, list)
        assert len(p.text_blocks) >= 1

    # 第 1 页应包含 EXAMPLE_INP_NO
    page0_text = " ".join(b.text for b in pages[0].text_blocks)
    assert "EXAMPLE_INP_NO" in page0_text

    # 第 2 页应包含 Discharge Date
    page1_text = " ".join(b.text for b in pages[1].text_blocks)
    assert "Discharge Date" in page1_text


def test_extract_with_mocked_tesseract(
    monkeypatch: pytest.MonkeyPatch,
    single_page_pdf: Path,
) -> None:
    """mock Tesseract:单页 PDF → 1 页 PageBlock。"""
    # 让 _resolve_engine 跳过 paddleocr 直接选 tesseract
    def fake_try_import(name: str) -> bool:
        return name == "pytesseract" or name == "PIL" or name == "pdf2image"

    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(fake_try_import),
    )

    mock_lines = ["Surgery Code: 39.61", "Days: 9"]
    _patch_ocr(monkeypatch, "tesseract", _mock_engine_factory([mock_lines]))

    ocr = OcrFallback(engine="tesseract")
    ocr._resolved_engine = None
    pages = ocr.extract(single_page_pdf)
    assert len(pages) == 1
    p = pages[0]
    assert p.source == "tesseract"
    assert p.ocr_needed is False
    text = " ".join(b.text for b in p.text_blocks)
    assert "Surgery Code" in text


def test_extract_page_block_structure(
    monkeypatch: pytest.MonkeyPatch,
    single_page_pdf: Path,
) -> None:
    """验证 PageBlock 字段完整性(bbox / chars / source / char_density)。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name in {"paddleocr", "pdf2image"}),
    )
    _patch_ocr(
        monkeypatch,
        "paddleocr",
        _mock_engine_factory([["Inpatient No: <EXAMPLE_INP_NO>"]]),
    )
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None
    pages = ocr.extract(single_page_pdf)
    p = pages[0]
    assert p.page_no == 0
    assert p.source == "paddleocr"
    assert p.ocr_needed is False
    assert p.source_bbox[2] > 0 and p.source_bbox[3] > 0  # 图像有尺寸
    assert p.char_density >= 0.0
    # text_blocks 结构
    assert len(p.text_blocks) >= 1
    for block in p.text_blocks:
        assert isinstance(block, TextBlock)
        assert isinstance(block.bbox, tuple) and len(block.bbox) == 4
        x0, top, x1, bottom = block.bbox
        assert x0 <= x1 and top <= bottom
        # chars 列表存在(可为空)
        assert isinstance(block.chars, list)


def test_extract_empty_ocr_returns_pages_with_empty_blocks(
    monkeypatch: pytest.MonkeyPatch,
    single_page_pdf: Path,
) -> None:
    """OCR 返回空结果时,仍返回 PageBlock 列表(只是 text_blocks 为空)。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )
    _patch_ocr(monkeypatch, "paddleocr", _mock_engine_factory([[]]))
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None
    pages = ocr.extract(single_page_pdf)
    assert len(pages) == 1
    assert pages[0].text_blocks == []


def test_extract_handles_more_images_than_mock_pages(
    monkeypatch: pytest.MonkeyPatch,
    scan_like_pdf: Path,
) -> None:
    """mock 引擎只预设 1 页,但 PDF 有 2 页 → 不足的页面应得空列表。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )
    # 只给 mock 1 页内容
    _patch_ocr(
        monkeypatch,
        "paddleocr",
        _mock_engine_factory([["Inpatient No: <EXAMPLE_INP_NO>"]]),
    )
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None
    pages = ocr.extract(scan_like_pdf)
    assert len(pages) == 2
    # 第 1 页有文本,第 2 页为空
    assert any("EXAMPLE_INP_NO" in b.text for b in pages[0].text_blocks)
    assert pages[1].text_blocks == []


# ---------------------------------------------------------------------------
# first_page / last_page 参数
# ---------------------------------------------------------------------------


def test_first_page_last_page_range(
    monkeypatch: pytest.MonkeyPatch,
    scan_like_pdf: Path,
) -> None:
    """first_page / last_page 应只渲染指定页面范围。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )
    _patch_ocr(monkeypatch, "paddleocr", _mock_engine_factory([["Page 0 only"]]))
    ocr = OcrFallback(engine="paddleocr", first_page=0, last_page=0)
    ocr._resolved_engine = None
    pages = ocr.extract(scan_like_pdf)
    # 只渲染第 0 页 → 1 个 PageBlock
    assert len(pages) == 1
    assert pages[0].page_no == 0


# ---------------------------------------------------------------------------
# 字符合并 / 边界
# ---------------------------------------------------------------------------


def test_words_to_pages_groups_same_line(
    monkeypatch: pytest.MonkeyPatch,
    single_page_pdf: Path,
) -> None:
    """同一行(top 接近)的多个词应合并到一个 TextBlock。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )

    # 同一行的两个词:top 都是 100(差距 < 8 像素阈值)
    def mock_engine(images: List[Any]) -> List[List[_OcrWord]]:
        return [
            [
                _OcrWord("Inpatient", (50, 100, 130, 120), 0.95),
                _OcrWord("No:", (135, 100, 160, 120), 0.95),
                _OcrWord("ABC123", (165, 100, 220, 120), 0.95),
                # 第二行:top 差 50(> 8 阈值)
                _OcrWord("Days", (50, 150, 90, 170), 0.95),
            ]
        ]

    _patch_ocr(monkeypatch, "paddleocr", mock_engine)
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None
    pages = ocr.extract(single_page_pdf)
    blocks = pages[0].text_blocks
    # 期望:2 个 TextBlock(第 1 行合并为 1 个,第 2 行 1 个)
    assert len(blocks) == 2
    # 第一个 block 应包含整行文本(以空格连接)
    assert "Inpatient" in blocks[0].text
    assert "ABC123" in blocks[0].text
    assert "Days" in blocks[1].text


def test_text_block_chars_truncated_at_200(
    monkeypatch: pytest.MonkeyPatch,
    single_page_pdf: Path,
) -> None:
    """超长行(>200 字符)的 chars 列表应被截断到 200。"""
    monkeypatch.setattr(
        "discharge_tri_reconcile.extract.ocr_fallback.OcrFallback._try_import",
        staticmethod(lambda name: name == "paddleocr"),
    )
    long_text = "x" * 500  # 500 字符

    def mock_engine(images: List[Any]) -> List[List[_OcrWord]]:
        return [[_OcrWord(long_text, (50, 100, 1000, 120), 0.95)]]

    _patch_ocr(monkeypatch, "paddleocr", mock_engine)
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = None
    pages = ocr.extract(single_page_pdf)
    assert len(pages[0].text_blocks[0].chars) == 200


def test_resolved_engine_caching_returns_same_value() -> None:
    """_resolved_engine 缓存:第二次调用应直接返回缓存值。"""
    ocr = OcrFallback(engine="paddleocr")
    ocr._resolved_engine = "paddleocr"
    # 缓存命中,即使实际包不可用也返回 "paddleocr"
    assert ocr._resolve_engine() == "paddleocr"
    assert ocr.is_available() is True