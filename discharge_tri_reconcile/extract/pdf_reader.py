"""PDF 抽取器: pdfplumber 优先 + PyMuPDF 回退.

抽取出院小结 PDF 的文本块(含字符级 bbox)与表格,统一输出结构
``List[PageBlock]``;扫描件(文本层缺失或字符密度过低)标记 ``OCR_NEEDED``,
供 OCR 兜底模块使用.

设计要点:
- 优先 pdfplumber:对中文医疗文档表格抽取更稳定
- 回退 PyMuPDF:在 pdfplumber 抛异常或文本层为空时启用
- 字符级 bbox 便于后续字段级对账时回溯来源坐标
- 损坏 PDF 抛 ``PdfCorruptedError`` 而非崩溃,上层可降级到 OCR
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class PdfCorruptedError(Exception):
    """PDF 文件损坏或不可解析时抛出."""


@dataclass
class TextBlock:
    """单段文本块,带字符级 bbox.

    Attributes:
        text: 文本内容(去除多余空白后)
        bbox: (x0, top, x1, bottom) 坐标(单位:pt,1pt=1/72 in)
        page_no: 所在页号(0-based)
        chars: 字符级详细定位(用于细粒度回溯)
    """

    text: str
    bbox: Tuple[float, float, float, float]
    page_no: int
    chars: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class TableBlock:
    """单张表格.

    Attributes:
        rows: list[list[str]],每行每列的字符串
        bbox: (x0, top, x1, bottom) 坐标
        page_no: 所在页号
    """

    rows: List[List[str]]
    bbox: Tuple[float, float, float, float]
    page_no: int


@dataclass
class PageBlock:
    """单页抽取结果.

    Attributes:
        page_no: 页号(0-based)
        text_blocks: 文本块列表(按阅读顺序)
        tables: 表格列表
        ocr_needed: 是否需要 OCR 兜底(扫描件或字符密度过低)
        source_bbox: 整页 bbox(用于页级回溯)
        source: 实际使用的抽取实现,``"pdfplumber"`` 或 ``"pymupdf"``
        char_density: 字符密度(字符数 / 页面面积),供 detect_scan 复用
    """

    page_no: int
    text_blocks: List[TextBlock] = field(default_factory=list)
    tables: List[TableBlock] = field(default_factory=list)
    ocr_needed: bool = False
    source_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    source: str = ""
    char_density: float = 0.0


# 字符密度阈值:低于此值认为是扫描件,需要 OCR
# 经验值:A4 页面 501235 pt^2,2000 字符的密度约 0.004。
# 设 0.0001 意味着:少于 ~50 字符/A4 即认为文本层不足。
DEFAULT_CHAR_DENSITY_THRESHOLD = 0.0001  # chars / pt^2


class PdfReader:
    """出院小结 PDF 抽取器.

    用法::

        reader = PdfReader("samples/case_001/discharge.pdf")
        pages = reader.extract_all()
        for p in pages:
            if p.ocr_needed:
                # 走 OCR 兜底
                ...

    Attributes:
        path: PDF 文件路径
        prefer: 优先抽取实现,``"pdfplumber"`` 或 ``"pymupdf"``
        char_density_threshold: 字符密度阈值,低于此值触发 OCR 标记
    """

    def __init__(
        self,
        path: str | Path,
        prefer: str = "pdfplumber",
        char_density_threshold: float = DEFAULT_CHAR_DENSITY_THRESHOLD,
    ) -> None:
        if prefer not in {"pdfplumber", "pymupdf"}:
            raise ValueError(f"prefer 必须是 pdfplumber 或 pymupdf,收到: {prefer!r}")
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.path}")
        self.prefer = prefer
        self.char_density_threshold = char_density_threshold

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def extract_all(self) -> List[PageBlock]:
        """抽取出院小结 PDF 全部页面.

        Returns:
            List[PageBlock],每页一个 PageBlock,带 text_blocks/tables/
            ocr_needed/source/source_bbox。

        Raises:
            PdfCorruptedError: PDF 不可读(损坏/密码保护/非 PDF 文件)。
        """
        try:
            if self.prefer == "pdfplumber":
                pages = self._extract_pdfplumber()
                # pdfplumber 抽取得到全空文本时回退 PyMuPDF
                if all(p.ocr_needed for p in pages) and len(pages) > 0:
                    fallback = self._extract_pymupdf()
                    # 仅在 PyMuPDF 真有内容时切换
                    if any(not p.ocr_needed for p in fallback):
                        return fallback
                return pages
            return self._extract_pymupdf()
        except PdfCorruptedError:
            raise
        except Exception as exc:  # pragma: no cover - 兜底
            # 最后一层兜底:抛出统一异常,便于上层决定 OCR 或人工介入
            raise PdfCorruptedError(
                f"PDF 抽取失败 ({self.path}): {exc}"
            ) from exc

    def detect_scan(self) -> bool:
        """检测是否扫描件:文本层缺失或字符密度过低。

        Returns:
            True 表示需要 OCR 兜底。
        """
        try:
            pages = self.extract_all()
        except PdfCorruptedError:
            return True
        if not pages:
            return True
        # 任一页为空或密度过低即认为扫描件
        return any(p.ocr_needed for p in pages)

    # ------------------------------------------------------------------
    # pdfplumber 实现
    # ------------------------------------------------------------------

    def _extract_pdfplumber(self) -> List[PageBlock]:
        try:
            import pdfplumber  # 延迟导入:确保依赖可缺失时不阻塞 import
        except ImportError as exc:
            raise PdfCorruptedError(
                "pdfplumber 未安装,请在 pyproject.toml 中安装后重试"
            ) from exc

        pages: List[PageBlock] = []
        try:
            with pdfplumber.open(str(self.path)) as pdf:
                if not pdf.pages:
                    raise PdfCorruptedError(
                        f"PDF 无页面或无法解析: {self.path}"
                    )
                for idx, page in enumerate(pdf.pages):
                    text_blocks: List[TextBlock] = []
                    tables: List[TableBlock] = []
                    # 逐字符级 bbox
                    try:
                        chars = page.chars or []
                    except Exception:
                        chars = []
                    # 用 words 聚合成 block(同一行的词合并)
                    try:
                        words = page.extract_words(extra_attrs=["fontname", "size"]) or []
                    except Exception:
                        words = []
                    # 按行 bbox 聚合 words → TextBlock
                    line_groups = self._group_words_by_line(words)
                    for line_words in line_groups:
                        if not line_words:
                            continue
                        text = " ".join(w["text"] for w in line_words).strip()
                        if not text:
                            continue
                        x0 = min(float(w["x0"]) for w in line_words)
                        x1 = max(float(w["x1"]) for w in line_words)
                        top = min(float(w["top"]) for w in line_words)
                        bottom = max(float(w["bottom"]) for w in line_words)
                        text_blocks.append(
                            TextBlock(
                                text=text,
                                bbox=(x0, top, x1, bottom),
                                page_no=idx,
                                chars=[
                                    {
                                        "text": c.get("text", ""),
                                        "x0": float(c.get("x0", 0.0)),
                                        "top": float(c.get("top", 0.0)),
                                        "x1": float(c.get("x1", 0.0)),
                                        "bottom": float(c.get("bottom", 0.0)),
                                    }
                                    for c in chars
                                    if (
                                        float(c.get("top", 0.0)) >= top - 0.5
                                        and float(c.get("bottom", 0.0)) <= bottom + 0.5
                                        and float(c.get("x0", 0.0)) >= x0 - 0.5
                                    )
                                ][:200],  # 截断字符,避免单 block 过大
                            )
                        )
                    # 表格抽取
                    try:
                        raw_tables = page.extract_tables() or []
                    except Exception:
                        raw_tables = []
                    for t in raw_tables:
                        rows = [[(cell or "").strip() for cell in row] for row in t]
                        # 表格 bbox 近似:用整页 bbox
                        bbox = (
                            float(page.bbox[0]),
                            float(page.bbox[1]),
                            float(page.bbox[2]),
                            float(page.bbox[3]),
                        )
                        tables.append(TableBlock(rows=rows, bbox=bbox, page_no=idx))

                    # 字符密度
                    total_chars = sum(len(w["text"]) for w in words)
                    page_area = max(
                        float(page.width) * float(page.height), 1.0
                    )
                    char_density = total_chars / page_area

                    # 整页 bbox
                    page_bbox = (
                        float(page.bbox[0]),
                        float(page.bbox[1]),
                        float(page.bbox[2]),
                        float(page.bbox[3]),
                    )
                    ocr_needed = (
                        total_chars == 0
                        or char_density < self.char_density_threshold
                    )

                    pages.append(
                        PageBlock(
                            page_no=idx,
                            text_blocks=text_blocks,
                            tables=tables,
                            ocr_needed=ocr_needed,
                            source_bbox=page_bbox,
                            source="pdfplumber",
                            char_density=char_density,
                        )
                    )
        except PdfCorruptedError:
            raise
        except Exception as exc:
            raise PdfCorruptedError(
                f"pdfplumber 解析失败: {exc}"
            ) from exc
        return pages

    @staticmethod
    def _group_words_by_line(
        words: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        """按 top 坐标聚合同一行的 words,返回有序的 line 组。"""
        if not words:
            return []
        sorted_words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
        lines: List[List[Dict[str, Any]]] = []
        current_line: List[Dict[str, Any]] = []
        current_top: Optional[float] = None
        for w in sorted_words:
            top = float(w["top"])
            if current_top is None or abs(top - current_top) <= 2.0:
                current_line.append(w)
                current_top = top if current_top is None else current_top
            else:
                if current_line:
                    lines.append(current_line)
                current_line = [w]
                current_top = top
        if current_line:
            lines.append(current_line)
        return lines

    # ------------------------------------------------------------------
    # PyMuPDF 回退实现
    # ------------------------------------------------------------------

    def _extract_pymupdf(self) -> List[PageBlock]:
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise PdfCorruptedError(
                "PyMuPDF 未安装,无法回退抽取"
            ) from exc

        pages: List[PageBlock] = []
        try:
            with fitz.open(str(self.path)) as doc:
                if doc.page_count == 0:
                    raise PdfCorruptedError(
                        f"PDF 无页面或无法解析: {self.path}"
                    )
                for idx, page in enumerate(doc):
                    text_blocks: List[TextBlock] = []
                    # 按 block 抽取,自带 bbox
                    try:
                        raw = page.get_text("dict") or {}
                    except Exception as exc:
                        raise PdfCorruptedError(
                            f"PyMuPDF 抽取出错: {exc}"
                        ) from exc
                    blocks = raw.get("blocks", [])
                    total_chars = 0
                    for b in blocks:
                        if b.get("type") != 0:  # 0 = 文本块
                            continue
                        bbox = tuple(float(x) for x in b.get("bbox", (0, 0, 0, 0)))
                        # 拼接块内所有 span 文本
                        text_pieces: List[str] = []
                        char_list: List[Dict[str, Any]] = []
                        for line in b.get("lines", []):
                            for span in line.get("spans", []):
                                span_text = span.get("text", "")
                                if span_text:
                                    text_pieces.append(span_text)
                                span_bbox = span.get("bbox", [0, 0, 0, 0])
                                for ch in span_text:
                                    char_list.append(
                                        {
                                            "text": ch,
                                            "x0": float(span_bbox[0]),
                                            "top": float(span_bbox[1]),
                                            "x1": float(span_bbox[2]),
                                            "bottom": float(span_bbox[3]),
                                        }
                                    )
                        text = " ".join(text_pieces).strip()
                        if not text:
                            continue
                        total_chars += len(text)
                        text_blocks.append(
                            TextBlock(
                                text=text,
                                bbox=bbox,  # type: ignore[arg-type]
                                page_no=idx,
                                chars=char_list[:200],
                            )
                        )
                    # 表格:PyMuPDF 需要 find_tables
                    tables: List[TableBlock] = []
                    try:
                        tabs = page.find_tables() or []
                        for t in tabs:
                            try:
                                rows = t.extract() or []
                            except Exception:
                                rows = []
                            bbox = tuple(float(x) for x in t.bbox)  # type: ignore[attr-defined]
                            tables.append(
                                TableBlock(
                                    rows=[
                                        [(cell or "").strip() for cell in row]
                                        for row in rows
                                    ],
                                    bbox=bbox,  # type: ignore[arg-type]
                                    page_no=idx,
                                )
                            )
                    except Exception:
                        # PyMuPDF 旧版可能不支持 find_tables,静默跳过
                        tables = []
                    page_area = max(
                        float(page.rect.width) * float(page.rect.height), 1.0
                    )
                    char_density = total_chars / page_area
                    page_bbox = (
                        float(page.rect.x0),
                        float(page.rect.y0),
                        float(page.rect.x1),
                        float(page.rect.y1),
                    )
                    ocr_needed = (
                        total_chars == 0
                        or char_density < self.char_density_threshold
                    )
                    pages.append(
                        PageBlock(
                            page_no=idx,
                            text_blocks=text_blocks,
                            tables=tables,
                            ocr_needed=ocr_needed,
                            source_bbox=page_bbox,
                            source="pymupdf",
                            char_density=char_density,
                        )
                    )
        except PdfCorruptedError:
            raise
        except Exception as exc:
            raise PdfCorruptedError(
                f"PyMuPDF 解析失败: {exc}"
            ) from exc
        return pages


__all__ = [
    "PdfReader",
    "PdfCorruptedError",
    "PageBlock",
    "TextBlock",
    "TableBlock",
    "DEFAULT_CHAR_DENSITY_THRESHOLD",
]