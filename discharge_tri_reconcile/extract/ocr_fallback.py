"""OCR 兜底抽取:扫描件 PDF 的多模态字段抽取.

设计目标
========
- ``PdfReader`` 在文本层缺失或字符密度过低时会把页面标记 ``ocr_needed=True``;
  上层调用本模块对扫描件做 OCR 兜底,输出与 ``PdfReader.extract_all()``
  一致的 ``List[PageBlock]`` 结构,便于字段级对账时统一回溯坐标。
- 优先使用 **PaddleOCR** (中文医疗场景表现稳定),不可用时降级到
  **Tesseract** (``pytesseract``);两者皆不可用时 ``is_available()`` 返回
  ``False``,上层应走"无 OCR 可用"分支(可能仅返回空文本块 + 告警)。
- 所有 OCR 引擎的导入都做成 **lazy + 容错**,避免环境缺包时拖垮整条导入链;
  测试可通过 ``monkeypatch`` 注入伪造 OCR 引擎,确保在缺包环境下也能跑通。

与 ``pdf_reader.py`` 的接口契约
==============================
- ``extract(path) -> List[PageBlock]`` 的字段含义与 ``PdfReader.extract_all()``
  完全一致:
  - ``text_blocks``:每段带 ``bbox`` 的文本块(含 ``chars`` 字符级列表)
  - ``tables``:OCR 阶段不强求表格结构,留空列表即可
  - ``ocr_needed``:**OCR 输出后设为 False** (因为已走 OCR 兜底,无需再次回退)
  - ``source``:"paddleocr" / "tesseract" / "mock"
  - ``char_density``:文本字符数 / 页面面积(供下游复用)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .pdf_reader import PageBlock, TableBlock, TextBlock


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 可注入的 OCR 引擎抽象(便于测试用 monkeypatch 替换)
# ---------------------------------------------------------------------------


@dataclass
class _OcrWord:
    """OCR 引擎返回的最小词级结果(内部归一化).

    Attributes:
        text: 识别出的文本片段(非空)
        bbox: (x0, top, x1, bottom) 像素坐标
        conf: 引擎置信度,0.0–1.0
    """

    text: str
    bbox: Tuple[float, float, float, float]
    conf: float


# 一个 OCR 引擎签名:输入一组 PIL Image,返回每张图的 _OcrWord 列表
OcrEngineFn = Callable[[Sequence[Any]], List[List[_OcrWord]]]


# ---------------------------------------------------------------------------
# OCR 引擎实现:延迟导入 + 容错
# ---------------------------------------------------------------------------


def _ocr_paddle(images: Sequence[Any]) -> List[List[_OcrWord]]:
    """PaddleOCR 引擎:中英文混合,输出词级 bbox + 置信度.

    Returns:
        与 images 等长的列表,每项为该页识别出的 _OcrWord 列表。
    """
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except ImportError as exc:  # pragma: no cover - 缺包由 is_available 拦
        raise RuntimeError(f"PaddleOCR 未安装: {exc}") from exc

    # lang='ch' 中文,'en' 英文;ch_ppocr_server_v2 是稳定版本
    ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
    results: List[List[_OcrWord]] = []
    for img in images:
        try:
            # PaddleOCR 接受 numpy ndarray 或 PIL Image
            import numpy as np  # noqa: F401  - 仅作 import 校验

            arr: Any = img
            if not hasattr(arr, "shape"):
                # PIL Image → numpy
                arr = np.array(img)
            raw = ocr.ocr(arr, cls=True)
        except Exception as exc:  # pragma: no cover - 引擎层异常
            logger.warning("PaddleOCR 识别失败: %s", exc)
            results.append([])
            continue
        words: List[_OcrWord] = []
        # PaddleOCR 返回 [[(bbox, (text, conf)), ...]] 或 [[[bbox, (text, conf)]]]
        # 兼容新旧两种返回结构
        try:
            page_lines = raw[0] if raw and isinstance(raw[0], list) else raw
        except Exception:
            page_lines = raw
        if not page_lines:
            results.append(words)
            continue
        for line in page_lines or []:
            try:
                if isinstance(line, list) and len(line) == 2 and isinstance(line[0], list):
                    bbox_pts = line[0]
                    text_conf = line[1]
                elif isinstance(line, list) and len(line) >= 2 and isinstance(line[-1], tuple):
                    bbox_pts = line[0] if isinstance(line[0], list) else line[:-1]
                    text_conf = line[-1]
                else:
                    continue
                if not text_conf or len(text_conf) < 2:
                    continue
                text, conf = text_conf[0], float(text_conf[1])
                if not text:
                    continue
                xs = [float(p[0]) for p in bbox_pts]
                ys = [float(p[1]) for p in bbox_pts]
                bbox = (min(xs), min(ys), max(xs), max(ys))
                words.append(_OcrWord(text=str(text), bbox=bbox, conf=conf))
            except Exception as exc:
                logger.debug("跳过一行 OCR 结果: %s", exc)
                continue
        results.append(words)
    return results


def _ocr_tesseract(images: Sequence[Any]) -> List[List[_OcrWord]]:
    """Tesseract 兜底:中英文混合 (chi_sim + eng)。"""
    try:
        import pytesseract  # type: ignore  # noqa: F401
        from PIL import Image  # type: ignore  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f"pytesseract/Pillow 未安装: {exc}") from exc

    results: List[List[_OcrWord]] = []
    for img in images:
        words: List[_OcrWord] = []
        try:
            data = pytesseract.image_to_data(
                img, lang="chi_sim+eng", output_type=pytesseract.Output.DICT
            )
        except Exception as exc:  # pragma: no cover - 引擎层异常
            logger.warning("Tesseract 识别失败: %s", exc)
            results.append(words)
            continue
        n = len(data.get("text", []))
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0
            # tesseract conf 是 -1..100;归一到 0..1
            if conf < 0:
                conf = 0.5
            else:
                conf = max(0.0, min(1.0, conf / 100.0))
            x = float(data["left"][i])
            y = float(data["top"][i])
            w = float(data["width"][i])
            h = float(data["height"][i])
            words.append(
                _OcrWord(text=text, bbox=(x, y, x + w, y + h), conf=conf)
            )
        results.append(words)
    return results


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


@dataclass
class OcrFallback:
    """OCR 兜底抽取器。

    Attributes:
        lang: 识别语种,默认 ``"ch+en"`` 中英混合
        engine: 首选引擎,``"paddleocr"`` / ``"tesseract"`` / ``"auto"``
        dpi: PDF 转图像的 DPI,默认 200(医疗文档常用精度)
        first_page: 起始页 (0-based),默认 None 表示从首页开始
        last_page: 结束页 (0-based, inclusive),默认 None 表示到末页
    """

    lang: str = "ch+en"
    engine: str = "auto"
    dpi: int = 200
    first_page: Optional[int] = None
    last_page: Optional[int] = None

    # 内部缓存的引擎解析结果(避免每次 extract 都探测)
    _resolved_engine: Optional[str] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # 构造期校验 engine 参数(避免 _resolve_engine 才报错)
        if self.engine not in {"auto", "paddleocr", "tesseract"}:
            raise ValueError(
                f"engine 必须是 auto/paddleocr/tesseract 之一,收到: {self.engine!r}"
            )

    # ------------------------------------------------------------------
    # 引擎探测
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """探测当前是否有可用 OCR 引擎。"""
        return self._resolve_engine() is not None

    def available_engines(self) -> List[str]:
        """列出当前环境实际可用的引擎列表(便于诊断 + 日志)。"""
        available: List[str] = []
        if self._try_import("paddleocr"):
            available.append("paddleocr")
        if self._try_import("pytesseract") and self._try_import("PIL"):
            available.append("tesseract")
        return available

    @staticmethod
    def _try_import(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    def _resolve_engine(self) -> Optional[str]:
        if self._resolved_engine is not None:
            return self._resolved_engine
        order: List[str]
        if self.engine == "auto":
            order = ["paddleocr", "tesseract"]
        elif self.engine in {"paddleocr", "tesseract"}:
            order = [self.engine, "tesseract" if self.engine == "paddleocr" else "paddleocr"]
        else:
            raise ValueError(
                f"engine 必须是 auto/paddleocr/tesseract 之一,收到: {self.engine!r}"
            )
        for name in order:
            if name == "paddleocr" and self._try_import("paddleocr"):
                self._resolved_engine = "paddleocr"
                return "paddleocr"
            if name == "tesseract" and self._try_import("pytesseract"):
                self._resolved_engine = "tesseract"
                return "tesseract"
        self._resolved_engine = ""
        return None

    # ------------------------------------------------------------------
    # PDF → 图像
    # ------------------------------------------------------------------

    def _pdf_to_images(self, path: Path) -> List[Any]:
        """把 PDF 每页渲染成 PIL Image 列表。

        优先用 ``pdf2image`` (基于 poppler,中文渲染稳定);不可用时降级
        到 PyMuPDF (``fitz``) 渲染矩阵生成 PNG 字节再解码为 PIL Image。
        """
        images: List[Any] = []
        if self._try_import("pdf2image"):
            try:
                from pdf2image import convert_from_path  # type: ignore

                pages = convert_from_path(
                    str(path),
                    dpi=self.dpi,
                    first_page=(self.first_page + 1) if self.first_page is not None else None,
                    last_page=(self.last_page + 1) if self.last_page is not None else None,
                )
                return list(pages)
            except Exception as exc:
                logger.warning("pdf2image 渲染失败,降级 PyMuPDF: %s", exc)

        # 回退 PyMuPDF
        try:
            import fitz  # type: ignore
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pdf2image 与 PyMuPDF 均不可用,无法渲染扫描件 PDF"
            ) from exc

        with fitz.open(str(path)) as doc:
            start = self.first_page or 0
            end = (self.last_page + 1) if self.last_page is not None else doc.page_count
            end = min(end, doc.page_count)
            zoom = self.dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for idx in range(start, end):
                page = doc.load_page(idx)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                # pix.samples 是 bytes,width*height*3 (RGB)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                images.append(img)
        return images

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def extract(self, path: str | Path) -> List[PageBlock]:
        """对扫描件 PDF 做 OCR,返回与 ``PdfReader.extract_all()`` 一致的结构。

        Args:
            path: PDF 文件路径

        Returns:
            List[PageBlock],每页一个;OCR 输出后 ``ocr_needed=False``。

        Raises:
            FileNotFoundError: 文件不存在
            RuntimeError: 无可用 OCR 引擎 + 无可用 PDF 渲染器
            ValueError: engine 参数非法
        """
        pdf_path = Path(path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

        engine_name = self._resolve_engine()
        if engine_name is None:
            raise RuntimeError(
                "无可用 OCR 引擎 (PaddleOCR/pytesseract 均未安装);"
                "请安装 paddleocr 或 pytesseract 后重试,"
                "或在测试中通过 monkeypatch 注入 mock 引擎"
            )

        images = self._pdf_to_images(pdf_path)
        if not images:
            logger.warning("PDF 渲染后无页面: %s", pdf_path)
            return []

        if engine_name == "paddleocr":
            engine_fn = _ocr_paddle
        elif engine_name == "tesseract":
            engine_fn = _ocr_tesseract
        else:  # pragma: no cover - 已 resolve,不该到这里
            raise RuntimeError(f"未实现的引擎: {engine_name}")

        per_page_words = engine_fn(images)

        # 把词级结果聚合成 PageBlock
        return self._words_to_pages(per_page_words, images, engine_name)

    # ------------------------------------------------------------------
    # 内部:词级 → PageBlock
    # ------------------------------------------------------------------

    @staticmethod
    def _words_to_pages(
        per_page_words: List[List[_OcrWord]],
        images: Sequence[Any],
        engine_name: str,
    ) -> List[PageBlock]:
        """把每页的词级结果聚合成 PageBlock。

        聚合策略:同一行 (top 接近) 的词合并为一个 TextBlock,行间距阈值 8 px。
        """
        pages: List[PageBlock] = []
        for idx, words in enumerate(per_page_words):
            text_blocks: List[TextBlock] = []
            if words:
                # 按 (top, x0) 排序
                sorted_words = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
                lines: List[List[_OcrWord]] = []
                current: List[_OcrWord] = []
                current_top: Optional[float] = None
                for w in sorted_words:
                    top = w.bbox[1]
                    if current_top is None or abs(top - current_top) <= 8.0:
                        current.append(w)
                        current_top = top if current_top is None else current_top
                    else:
                        if current:
                            lines.append(current)
                        current = [w]
                        current_top = top
                if current:
                    lines.append(current)
                for line_words in lines:
                    if not line_words:
                        continue
                    text = " ".join(w.text for w in line_words).strip()
                    if not text:
                        continue
                    x0 = min(w.bbox[0] for w in line_words)
                    top = min(w.bbox[1] for w in line_words)
                    x1 = max(w.bbox[2] for w in line_words)
                    bottom = max(w.bbox[3] for w in line_words)
                    # 字符级 bbox:用词级近似(每个字符 = 该词的 bbox)
                    chars = [
                        {
                            "text": ch,
                            "x0": float(w.bbox[0]),
                            "top": float(w.bbox[1]),
                            "x1": float(w.bbox[2]),
                            "bottom": float(w.bbox[3]),
                            "conf": float(w.conf),
                        }
                        for w in line_words
                        for ch in w.text
                    ][:200]  # 截断,避免单 block 过大
                    text_blocks.append(
                        TextBlock(
                            text=text,
                            bbox=(x0, top, x1, bottom),
                            page_no=idx,
                            chars=chars,
                        )
                    )

            # 页面 bbox / 字符密度
            try:
                from PIL import Image as _PILImage  # type: ignore

                w_px, h_px = images[idx].size  # type: ignore[attr-defined]
            except Exception:
                w_px, h_px = 0, 0
            page_bbox = (0.0, 0.0, float(w_px), float(h_px))
            total_chars = sum(len(w.text) for w in words)
            page_area = max(float(w_px) * float(h_px), 1.0)
            char_density = total_chars / page_area

            pages.append(
                PageBlock(
                    page_no=idx,
                    text_blocks=text_blocks,
                    tables=[],  # OCR 阶段不强求表格结构
                    ocr_needed=False,  # 已走 OCR 兜底,不再二次回退
                    source_bbox=page_bbox,
                    source=engine_name,
                    char_density=char_density,
                )
            )
        return pages


__all__ = [
    "OcrFallback",
    "_OcrWord",
]