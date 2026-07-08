/**
 * Field-level diff between extracted PDF fields and EMR fields.
 *
 * Categories: MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH / RANGE_OVERFLOW
 * These align with the four diff types produced by the Python reconcile
 * engine (see discharge_tri_reconcile/reconcile/diff_classifier.py) so a
 * caller can chain the two pipelines.
 *
 * Two diff flavours:
 *   - diffAgainstEmr (categorised, used by API)
 *   - structuralDiff (json-diff library, structural, used for richer diagnostics)
 */

import jsonDiff from 'json-diff';
import type { ExtractedField } from './extract.js';
import { SUPPORTED_FIELDS, type DiffEntry, type SupportedField } from './schema.js';

const RANGE_FIELDS: SupportedField[] = ['rescue_count', 'days', 'abx_days'];
const CODE_FIELDS: SupportedField[] = ['primary_dx_code', 'surgery_code'];
const DATE_FIELDS: SupportedField[] = ['adm_date', 'dis_date'];

interface CompareOptions {
  emrFields: Record<string, string | number | null>;
  pdfFields: ExtractedField[];
}

interface RawDiff {
  diff_type: DiffEntry['diff_type'];
  message: string;
  confidence: number;
}

function classify(
  field: SupportedField,
  pdfVal: string | number | null,
  emrVal: string | number | null,
  diff: RawDiff,
): DiffEntry {
  return {
    field_name: field,
    pdf_value: pdfVal ?? null,
    emr_value: emrVal ?? null,
    diff_type: diff.diff_type,
    confidence: diff.confidence,
    message: diff.message,
  };
}

function normaliseCodeLike(v: string | number | null): string {
  if (v === null || v === undefined) return '';
  return String(v).trim().toUpperCase();
}

function normaliseDate(v: string | number | null): string {
  if (v === null || v === undefined) return '';
  // Normalise YYYY/MM/DD, YYYYMMDD → YYYY-MM-DD before comparing.
  return String(v).trim().replace(/\//g, '-').replace(/\./g, '-');
}

function normalisePrimitive(v: string | number | null): string | number | null {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number') return v;
  const trimmed = v.trim();
  if (trimmed === '') return null;
  const asNum = Number(trimmed);
  if (!Number.isNaN(asNum) && Number.isFinite(asNum) && /^-?\d+(\.\d+)?$/.test(trimmed)) {
    return asNum;
  }
  return trimmed;
}

/**
 * Field-level diff logic.
 *
 * Returns an entry **for every supported field**, even when both sides are
 * empty — this makes "no diffs observed" easy to verify at the API edge.
 *
 * Rules applied in order:
 *   1. Both missing → skip (no claim made by either side)
 *   2. Either missing → MISSING
 *   3. Range fields (rescue_count / days / abx_days) negative → RANGE_OVERFLOW
 *   4. Code fields (ICD codes) differing only in casing → CODE_VERSION_MISMATCH
 *   5. Otherwise, value-equal? no → CALIBER_MISMATCH
 */
export function diffAgainstEmr(opts: CompareOptions): DiffEntry[] {
  const { emrFields, pdfFields } = opts;

  const pdfByField = new Map<SupportedField, ExtractedField>();
  for (const f of pdfFields) pdfByField.set(f.field_name, f);

  const diffs: DiffEntry[] = [];
  for (const field of SUPPORTED_FIELDS) {
    const pdfEntry = pdfByField.get(field);
    const pdfVal = pdfEntry?.value ?? null;
    const emrValRaw = emrFields[field];

    const pdfMissing = pdfVal === null || pdfVal === undefined || String(pdfVal).trim() === '';
    const emrMissing =
      emrValRaw === undefined || emrValRaw === null || String(emrValRaw).trim() === '';

    // Skip when neither side supplies a value — that's "neither side claims it",
    // not a diff.
    if (pdfMissing && emrMissing) {
      continue;
    }

    const pdfNorm = normalisePrimitive(pdfVal);
    const emrNorm = normalisePrimitive(emrValRaw ?? null);

    // (1) MISSING — pdf has no value OR emr has no value
    if (pdfMissing) {
      diffs.push(
        classify(field, pdfVal ?? null, emrValRaw ?? null, {
          diff_type: 'MISSING',
          message: `PDF side has no value for ${field}; EMR reports ${emrNorm ?? 'null'}.`,
          confidence: 0.95,
        }),
      );
      continue;
    }
    if (emrMissing) {
      diffs.push(
        classify(field, pdfVal ?? null, emrValRaw ?? null, {
          diff_type: 'MISSING',
          message: `EMR side has no value for ${field}; PDF reports ${pdfNorm ?? 'null'}.`,
          confidence: 0.9,
        }),
      );
      continue;
    }

    // (2) RANGE_OVERFLOW — rescue_count / days / abx_days bounds (negative)
    if (RANGE_FIELDS.includes(field)) {
      if (typeof pdfNorm === 'number' && typeof emrNorm === 'number') {
        if (pdfNorm < 0) {
          diffs.push(
            classify(field, pdfVal ?? null, emrValRaw ?? null, {
              diff_type: 'RANGE_OVERFLOW',
              message: `${field}=${pdfNorm} is negative (EMR=${emrNorm}).`,
              confidence: 0.95,
            }),
          );
          continue;
        }
        if (emrNorm < 0) {
          diffs.push(
            classify(field, pdfVal ?? null, emrValRaw ?? null, {
              diff_type: 'RANGE_OVERFLOW',
              message: `${field}=${emrNorm} on EMR side is negative (PDF=${pdfNorm}).`,
              confidence: 0.95,
            }),
          );
          continue;
        }
      }
    }

    // (3) CODE_VERSION_MISMATCH — code-like fields differing in casing only
    if (CODE_FIELDS.includes(field)) {
      // Compare the raw strings (before normalisation) to detect casing-only mismatches.
      const pdfRaw = String(pdfVal).trim();
      const emrRaw = String(emrValRaw).trim();
      const pdfUp = pdfRaw.toUpperCase();
      const emrUp = emrRaw.toUpperCase();
      if (pdfUp === emrUp && pdfRaw !== emrRaw) {
        // Differing only in casing → version/casing mismatch
        diffs.push(
          classify(field, pdfVal ?? null, emrValRaw ?? null, {
            diff_type: 'CODE_VERSION_MISMATCH',
            message: `${field} differs only in casing: pdf=${pdfRaw}, emr=${emrRaw}.`,
            confidence: 0.7,
          }),
        );
        continue;
      }
    }

    // (4) Primitive equality (with code-case / date-format normalisation)
    let equal: boolean;
    if (CODE_FIELDS.includes(field)) {
      equal = normaliseCodeLike(pdfVal) === normaliseCodeLike(emrValRaw);
    } else if (DATE_FIELDS.includes(field)) {
      equal = normaliseDate(pdfVal) === normaliseDate(emrValRaw);
    } else {
      equal = pdfNorm === emrNorm;
    }

    if (!equal) {
      diffs.push(
        classify(field, pdfVal ?? null, emrValRaw ?? null, {
          diff_type: 'CALIBER_MISMATCH',
          message: `${field} differs: pdf=${pdfVal ?? 'null'} vs emr=${emrValRaw ?? 'null'}.`,
          confidence: 0.85,
        }),
      );
    }
  }
  return diffs;
}

/**
 * Structural field-level diff via the `json-diff` package.
 *
 * Note: `json-diff.diff(a, b)` returns a **nested change object** (or undefined
 * when inputs are identical). For example:
 *   diff({days:5, dx:'I50'}, {days:7, dx:'I50'}) → { days: {__old: 5, __new: 7} }
 *   diff({a:1}, {a:1})                            → undefined
 *
 * We flatten that nested representation into a list of leaf-level changes
 * with `{field, op, oldValue, newValue}` entries, and group by field for
 * easy downstream consumption.
 *
 * Why two diffs: categorised diff tells the user WHAT category (MISSING vs
 * CALIBER_MISMATCH etc.); structural diff tells the user WHICH sub-field
 * inside an object differs (e.g. `metadata.version` vs `metadata.locale`).
 */
export interface StructuralDiffEntry {
  field: string;
  op: 'changed' | 'added' | 'removed';
  oldValue: unknown;
  newValue: unknown;
}

export interface StructuralDiffResult {
  changes: StructuralDiffEntry[];
  byField: Record<string, StructuralDiffEntry[]>;
  changeCount: number;
}

/**
 * Recursively flatten json-diff's nested change object into leaf-level
 * entries. json-diff uses these conventions:
 *   - { __old: x, __new: y }              → changed (or added/removed when x/y is undefined)
 *   - key__added: v                       → field was added (only in b)
 *   - key__deleted: v                     → field was removed (only in a)
 *   - { ... }                             → nested object change
 *   - [n]                                 → array-indexed change
 */
function flatten(
  node: unknown,
  prefix: string,
  out: StructuralDiffEntry[],
): void {
  if (node === null || typeof node !== 'object') return;
  const obj = node as Record<string, unknown>;
  const hasOldKey = '__old' in obj;
  const hasNewKey = '__new' in obj;
  if (hasOldKey || hasNewKey) {
    const oldValue = obj.__old;
    const newValue = obj.__new;
    let op: StructuralDiffEntry['op'];
    if (oldValue === undefined && newValue !== undefined) op = 'added';
    else if (newValue === undefined && oldValue !== undefined) op = 'removed';
    else op = 'changed';
    out.push({ field: prefix, op, oldValue, newValue });
    return;
  }
  for (const key of Object.keys(obj)) {
    if (key.endsWith('__added')) {
      const realKey = key.slice(0, -'__added'.length);
      const fieldName = prefix ? `${prefix}.${realKey}` : realKey;
      out.push({ field: fieldName, op: 'added', oldValue: undefined, newValue: obj[key] });
      continue;
    }
    if (key.endsWith('__deleted')) {
      const realKey = key.slice(0, -'__deleted'.length);
      const fieldName = prefix ? `${prefix}.${realKey}` : realKey;
      out.push({ field: fieldName, op: 'removed', oldValue: obj[key], newValue: undefined });
      continue;
    }
    const child = obj[key];
    const nextPrefix = prefix ? `${prefix}.${key}` : key;
    flatten(child, nextPrefix, out);
  }
}

export function structuralDiff(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): StructuralDiffResult {
  const raw = jsonDiff.diff(a, b);
  const changes: StructuralDiffEntry[] = [];
  flatten(raw, '', changes);

  const byField: Record<string, StructuralDiffEntry[]> = {};
  for (const c of changes) {
    if (!byField[c.field]) byField[c.field] = [];
    byField[c.field]!.push(c);
  }

  return { changes, byField, changeCount: changes.length };
}

/**
 * Convenience: filter diff entries by diff_type. Useful for callers that only
 * want to inspect a subset (e.g. only RANGE_OVERFLOW items).
 */
export function filterByDiffType(
  diffs: DiffEntry[],
  type: DiffEntry['diff_type'],
): DiffEntry[] {
  return diffs.filter((d) => d.diff_type === type);
}

/**
 * Convenience: group diff entries by diff_type into a count map.
 */
export function countByDiffType(diffs: DiffEntry[]): Record<DiffEntry['diff_type'], number> {
  const out: Record<DiffEntry['diff_type'], number> = {
    MISSING: 0,
    CALIBER_MISMATCH: 0,
    CODE_VERSION_MISMATCH: 0,
    RANGE_OVERFLOW: 0,
  };
  for (const d of diffs) out[d.diff_type] += 1;
  return out;
}