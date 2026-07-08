/**
 * Field extraction from PDF text blocks.
 *
 * Strategy:
 *   1. Unpack PDF via pdf-parse (text-first) → page-by-page text blocks.
 *      Fallback to pdfjs-dist if pdf-parse throws or returns no text.
 *   2. If on the LLM path, call the Anthropic Messages API with a strict
 *      JSON Schema prompt → retrieve structured fields (with retry + timeout).
 *   3. Otherwise, run a regex-based fallback that matches the canonical
 *      field names (inpatient_no / ICD codes / dates / numbers).
 *
 * The extraction is deliberately tolerant: a missing field becomes
 * `null` rather than throwing, so the diff step can flag it as MISSING.
 */

import Anthropic from '@anthropic-ai/sdk';
import { Buffer } from 'node:buffer';
import type { ServiceConfig } from './config.js';
import { isLlmUsable } from './config.js';
import { SUPPORTED_FIELDS, type SupportedField } from './schema.js';

export interface ExtractedField {
  field_name: SupportedField;
  value: string | number | null;
  confidence: number;
  source_page: number | null;
  source_bbox: { x0: number; top: number; x1: number; bottom: number } | null;
  used_llm: boolean;
}

const JSON_SCHEMA_HINT = `{
  "inpatient_no": "string|null",
  "adm_date": "string|null (YYYY-MM-DD)",
  "dis_date": "string|null (YYYY-MM-DD)",
  "primary_dx_code": "string|null (ICD-10, e.g. I50.9)",
  "surgery_code": "string|null (ICD-9-CM-3, e.g. 36.06)",
  "rescue_count": "number|null",
  "days": "number|null",
  "abx_days": "number|null"
}`;

const STRICT_SYSTEM_PROMPT = `You are a careful, factual medical-records parser.
Extract ONLY the following structured fields from the discharge summary text.
Return a strict JSON object with these exact keys. Do NOT add commentary,
evaluation, or imputation. If a field is not found, set it to null.

${JSON_SCHEMA_HINT}

Rules:
1. Reply with valid JSON only (no markdown fences).
2. Do NOT change or guess values.
3. Do NOT explain your reasoning in the reply body.
4. Only return null when you cannot confidently extract.
`;

/** Default retry config — overridable via FieldExtractor constructor. */
export interface RetryConfig {
  maxRetries: number;
  baseDelayMs: number;
  timeoutMs: number;
}

export const DEFAULT_RETRY_CONFIG: RetryConfig = {
  maxRetries: 3,
  baseDelayMs: 500,
  timeoutMs: 30_000,
};

export class FieldExtractor {
  private readonly cfg: ServiceConfig;
  private readonly client: Anthropic | null;
  private readonly retry: RetryConfig;

  constructor(
    cfg: ServiceConfig,
    client?: Anthropic | null,
    retry?: Partial<RetryConfig>,
  ) {
    this.cfg = cfg;
    this.client = client ?? null;
    this.retry = { ...DEFAULT_RETRY_CONFIG, ...(retry ?? {}) };
  }

  /**
   * Extract canonical fields from PDF bytes.
   *
   * @param pdfBuffer Raw PDF bytes (parsed downstream).
   * @param preExtracted Optional pre-extracted fields (skips PDF parsing).
   *                    Useful for tests, offline replay, or when the caller
   *                    already has the structured data.
   */
  async extract(
    pdfBuffer: Buffer | null,
    preExtracted?: Record<string, string | number | null>,
  ): Promise<ExtractedField[]> {
    if (preExtracted && Object.keys(preExtracted).length > 0) {
      return this.fromRecord(preExtracted, false /* not from PDF */);
    }

    if (!pdfBuffer) {
      // No data at all → emit all-null skeleton to make MISSING explicit.
      return this.skeletonAll();
    }

    const textBlocks = await this.unpackPdf(pdfBuffer);
    if (isLlmUsable(this.cfg) && this.client) {
      try {
        const llmResult = await this.callLlmWithRetry(textBlocks);
        return this.fromRecord(llmResult, true);
      } catch (err) {
        // Fall back to regex on LLM failure.
        // eslint-disable-next-line no-console
        console.warn('[extract] LLM call failed, falling back to regex:', err);
      }
    }
    return this.regexFallback(textBlocks);
  }

  /**
   * Unpack PDF into per-page text strings (best-effort, no OCR).
   *
   * Strategy: try pdf-parse first (text-first, fast). If it throws or returns
   * no text, fall back to pdfjs-dist (lower-level, handles more malformed PDFs).
   * Both importers are tolerant: corrupted PDFs return an empty array rather
   * than throwing.
   */
  async unpackPdf(pdfBuffer: Buffer): Promise<string[]> {
    const fromPdfParse = await this._unpackViaPdfParse(pdfBuffer);
    if (fromPdfParse.length > 0) {
      return fromPdfParse;
    }
    // pdf-parse produced nothing → try pdfjs-dist as a deeper fallback.
    return this._unpackViaPdfjsDist(pdfBuffer);
  }

  private async _unpackViaPdfParse(pdfBuffer: Buffer): Promise<string[]> {
    try {
      // pdf-parse is CommonJS; under ESM `import` works via the default export shim.
      // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires
      const pdfParse = (await import('pdf-parse')).default;
      const parsed = await pdfParse(pdfBuffer);
      const text = parsed.text ?? '';
      if (!text.trim()) return [];
      // Split text by form-feed (page boundary) when present, otherwise wrap.
      const pages = text.split(/\f/);
      return pages.length > 0 ? pages.map((p: string) => p) : [text];
    } catch (err) {
      // eslint-disable-next-line no-console
      console.warn('[extract] pdf-parse failed:', (err as Error).message);
      return [];
    }
  }

  private async _unpackViaPdfjsDist(pdfBuffer: Buffer): Promise<string[]> {
    try {
      // pdfjs-dist legacy build: synchronous-friendly in Node. Dynamic import
      // keeps it optional and avoids loading ~2MB on the hot path.
      const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
      const loadingTask = pdfjs.getDocument({
        data: new Uint8Array(pdfBuffer),
        disableFontFace: true,
        useSystemFonts: false,
      });
      const doc = await loadingTask.promise;
      const pages: string[] = [];
      for (let i = 1; i <= doc.numPages; i++) {
        const page = await doc.getPage(i);
        const content = await page.getTextContent();
        const text = content.items
          .map((item: unknown) => {
            const it = item as { str?: string };
            return typeof it.str === 'string' ? it.str : '';
          })
          .join(' ');
        pages.push(text);
      }
      return pages;
    } catch (err) {
      // eslint-disable-next-line no-console
      console.warn('[extract] pdfjs-dist fallback failed:', (err as Error).message);
      return [];
    }
  }

  /**
   * Call the Anthropic SDK with retry + exponential backoff + per-call timeout.
   * Exposed separately so tests can verify retry behaviour without going through
   * the full `extract()` pipeline.
   */
  async callLlmWithRetry(
    textBlocks: string[],
  ): Promise<Record<string, string | number | null>> {
    if (!this.client) {
      throw new Error('Anthropic client not initialised');
    }
    const joined = textBlocks.join('\n\n').slice(0, 20000); // safety cap
    let lastErr: unknown = null;
    for (let attempt = 0; attempt <= this.retry.maxRetries; attempt++) {
      try {
        return await this._callLlmOnce(joined);
      } catch (err) {
        lastErr = err;
        const isLast = attempt === this.retry.maxRetries;
        if (isLast) break;
        // Exponential backoff: 500ms, 1000ms, 2000ms, ...
        const delay = this.retry.baseDelayMs * 2 ** attempt;
        // eslint-disable-next-line no-console
        console.warn(
          `[extract] LLM attempt ${attempt + 1} failed, retrying in ${delay}ms:`,
          (err as Error).message,
        );
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  }

  private async _callLlmOnce(
    joined: string,
  ): Promise<Record<string, string | number | null>> {
    if (!this.client) {
      throw new Error('Anthropic client not initialised');
    }
    const response = await this._withTimeout(
      this.client.messages.create({
        model: this.cfg.MODEL_NAME,
        max_tokens: 1024,
        system: STRICT_SYSTEM_PROMPT,
        messages: [
          {
            role: 'user',
            content: `Discharge summary text:\n\n${joined}\n\nReturn the JSON object.`,
          },
        ],
      }),
      this.retry.timeoutMs,
    );

    const content = response.content?.[0];
    if (!content || content.type !== 'text') {
      throw new Error('LLM returned non-text content');
    }
    const text = content.text.trim();
    return this.parseStrictJson(text);
  }

  /**
   * Wrap a promise with a timeout. Resolves with the original value, or rejects
   * with a TimeoutError if the deadline is hit.
   */
  private _withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`LLM call timed out after ${ms}ms`)), ms);
      p.then(
        (v) => {
          clearTimeout(timer);
          resolve(v);
        },
        (err) => {
          clearTimeout(timer);
          reject(err);
        },
      );
    });
  }

  /**
   * Parse the LLM's strict-JSON reply into our Record shape. Tolerant to:
   *   - markdown ```json fences
   *   - trailing/leading whitespace
   *   - extra fields (silently dropped)
   * Strict: throws on parse error (caller decides whether to retry / fallback).
   */
  parseStrictJson(text: string): Record<string, string | number | null> {
    // Strip optional code fences if a model "decorated" the reply.
    const cleaned = text
      .replace(/^```(?:json)?\s*/i, '')
      .replace(/\s*```$/i, '')
      .trim();
    const obj = JSON.parse(cleaned) as Record<string, unknown>;
    const result: Record<string, string | number | null> = {};
    for (const field of SUPPORTED_FIELDS) {
      const v = obj[field];
      if (v === null || v === undefined) {
        result[field] = null;
      } else if (typeof v === 'number' || typeof v === 'string') {
        result[field] = v;
      } else {
        result[field] = String(v);
      }
    }
    return result;
  }

  private regexFallback(textBlocks: string[]): ExtractedField[] {
    const joined = textBlocks.join('\n');
    const dateRe = /(\d{4})[-\/.](\d{1,2})[-\/.](\d{1,2})/;
    const icdRe = /\b([A-Z]\d{2}(?:\.\d{1,3})?)\b/;
    const icd9Re = /\b(\d{2}\.\d{2,3})\b/;

    /**
     * Run a regex and return the captured group if present, else the full match.
     * - Use `m[1]` when regex has a capturing group → return just the value.
     * - Use `m[0]` when regex has no capturing group → return the whole hit.
     */
    const pickValue = (re: RegExp): string | null => {
      const m = joined.match(re);
      if (!m) return null;
      return (m[1] ?? m[0]) as string;
    };

    const dict: Record<string, string | number | null> = {
      inpatient_no: pickValue(/住院号[:：\s]*([A-Za-z0-9\-]+)/) ??
        pickValue(/Inpatient\s*No[:：\s]*([A-Za-z0-9\-]+)/i),
      adm_date: (() => {
        const m = joined.match(/入院[:：\s]*(\d{4}[-\/.]\d{1,2}[-\/.]\d{1,2})/);
        if (m && m[1]) return m[1];
        const f = joined.match(dateRe);
        return f && f[1] && f[2] && f[3]
          ? `${f[1]}-${f[2].padStart(2, '0')}-${f[3].padStart(2, '0')}`
          : null;
      })(),
      dis_date: (() => {
        const m = joined.match(/出院[:：\s]*(\d{4}[-\/.]\d{1,2}[-\/.]\d{1,2})/);
        if (m && m[1]) return m[1];
        return null;
      })(),
      primary_dx_code: (() => {
        const m = joined.match(/主要诊断[:：\s]*([A-Z]\d{2}(?:\.\d{1,3})?)/);
        if (m && m[1]) return m[1];
        return pickValue(icdRe);
      })(),
      surgery_code: (() => {
        const m = joined.match(/手术[:：\s]*([\d]{2}\.\d{2,3})/);
        if (m && m[1]) return m[1];
        return pickValue(icd9Re);
      })(),
      rescue_count: (() => {
        const m = joined.match(/抢救[:：\s]*([0-9]+)/);
        return m && m[1] ? Number(m[1]) : null;
      })(),
      days: (() => {
        const m = joined.match(/住院天数[:：\s]*([0-9]+)/);
        return m && m[1] ? Number(m[1]) : null;
      })(),
      abx_days: (() => {
        const m = joined.match(/抗菌药[^0-9]{0,8}(?:天数|使用天数)[:：\s]*([0-9]+)/);
        return m && m[1] ? Number(m[1]) : null;
      })(),
    };

    return this.fromRecord(dict, false);
  }

  private fromRecord(
    dict: Record<string, string | number | null>,
    usedLlm: boolean,
  ): ExtractedField[] {
    return SUPPORTED_FIELDS.map((field) => ({
      field_name: field,
      value: dict[field] ?? null,
      confidence: dict[field] === null || dict[field] === undefined ? 0.0 : 0.85,
      source_page: null,
      source_bbox: null,
      used_llm: usedLlm,
    }));
  }

  private skeletonAll(): ExtractedField[] {
    return SUPPORTED_FIELDS.map((field) => ({
      field_name: field,
      value: null,
      confidence: 0,
      source_page: null,
      source_bbox: null,
      used_llm: false,
    }));
  }
}