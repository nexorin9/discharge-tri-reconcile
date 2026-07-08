/**
 * Field-level diff tests covering all four diff categories + boundary cases.
 *
 * Coverage (per Phase 3 task 31):
 *   - 4 category coverage: MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH / RANGE_OVERFLOW
 *   - boundary: both sides missing → skip
 *   - boundary: pdf only / emr only
 *   - boundary: EMR-side RANGE_OVERFLOW (negative)
 *   - date-format normalisation: YYYY/MM/DD vs YYYY-MM-DD treated equal
 *   - filterByDiffType helper
 *   - countByDiffType helper
 *   - structuralDiff via json-diff
 */

import { describe, it, expect } from 'vitest';
import {
  diffAgainstEmr,
  structuralDiff,
  filterByDiffType,
  countByDiffType,
} from '../src/diff.js';
import { SUPPORTED_FIELDS, type SupportedField } from '../src/schema.js';
import type { ExtractedField } from '../src/extract.js';

function pdfRecord(values: Partial<Record<SupportedField, string | number | null>>): ExtractedField[] {
  return SUPPORTED_FIELDS.map((field_name) => ({
    field_name,
    value: values[field_name] ?? null,
    confidence: values[field_name] === undefined ? 0 : 0.9,
    source_page: null,
    source_bbox: null,
    used_llm: false,
  }));
}

describe('diffAgainstEmr — 4 category coverage', () => {
  it('CALIBER_MISMATCH when primitive values differ', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5 },
      pdfFields: pdfRecord({ days: 7 }),
    });
    expect(out).toHaveLength(1);
    const first = out[0];
    expect(first).toBeDefined();
    expect(first!.diff_type).toBe('CALIBER_MISMATCH');
    expect(first!.message).toMatch(/days differs/);
  });

  it('MISSING when EMR side is empty', () => {
    const out = diffAgainstEmr({
      emrFields: {},
      pdfFields: pdfRecord({ days: 5 }),
    });
    expect(out.some((d) => d.diff_type === 'MISSING')).toBe(true);
    const diff = out.find((d) => d.field_name === 'days');
    expect(diff?.diff_type).toBe('MISSING');
  });

  it('MISSING when PDF side is empty', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5 },
      pdfFields: pdfRecord({}),
    });
    expect(out.some((d) => d.field_name === 'days')).toBe(true);
    const diff = out.find((d) => d.field_name === 'days');
    expect(diff?.diff_type).toBe('MISSING');
  });

  it('CODE_VERSION_MISMATCH when codes differ only in casing', () => {
    const out = diffAgainstEmr({
      emrFields: { primary_dx_code: 'I50.9' },
      pdfFields: pdfRecord({ primary_dx_code: 'i50.9' }),
    });
    const d = out.find((x) => x.field_name === 'primary_dx_code');
    expect(d?.diff_type).toBe('CODE_VERSION_MISMATCH');
  });

  it('RANGE_OVERFLOW when rescue_count is negative (PDF side)', () => {
    const out = diffAgainstEmr({
      emrFields: { rescue_count: 0 },
      pdfFields: pdfRecord({ rescue_count: -2 }),
    });
    const d = out.find((x) => x.field_name === 'rescue_count');
    expect(d?.diff_type).toBe('RANGE_OVERFLOW');
    expect(d?.message).toMatch(/negative/);
  });

  it('RANGE_OVERFLOW when abx_days is negative (EMR side)', () => {
    const out = diffAgainstEmr({
      emrFields: { abx_days: -1 },
      pdfFields: pdfRecord({ abx_days: 4 }),
    });
    const d = out.find((x) => x.field_name === 'abx_days');
    expect(d?.diff_type).toBe('RANGE_OVERFLOW');
    expect(d?.message).toMatch(/EMR/);
  });

  it('returns empty array when values match exactly', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5, primary_dx_code: 'I50.9', rescue_count: 0 },
      pdfFields: pdfRecord({ days: 5, primary_dx_code: 'I50.9', rescue_count: 0 }),
    });
    expect(out).toHaveLength(0);
  });
});

describe('diffAgainstEmr — boundary cases', () => {
  it('skips fields when BOTH sides are missing', () => {
    const out = diffAgainstEmr({
      emrFields: {},
      pdfFields: pdfRecord({}),
    });
    expect(out).toHaveLength(0);
  });

  it('handles null vs null as "both missing"', () => {
    const pdfFields: ExtractedField[] = SUPPORTED_FIELDS.map((f) => ({
      field_name: f,
      value: null,
      confidence: 0,
      source_page: null,
      source_bbox: null,
      used_llm: false,
    }));
    const out = diffAgainstEmr({ emrFields: {}, pdfFields });
    expect(out).toHaveLength(0);
  });

  it('treats empty string as missing', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5 },
      pdfFields: pdfRecord({ days: '   ' }),
    });
    const d = out.find((x) => x.field_name === 'days');
    expect(d?.diff_type).toBe('MISSING');
  });

  it('coerces numeric strings for primitive comparison', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5 },
      pdfFields: pdfRecord({ days: '5' }),
    });
    expect(out).toHaveLength(0);
  });

  it('flags CALIBER_MISMATCH on numeric strings with different values', () => {
    const out = diffAgainstEmr({
      emrFields: { days: '5' },
      pdfFields: pdfRecord({ days: '7' }),
    });
    const d = out.find((x) => x.field_name === 'days');
    expect(d?.diff_type).toBe('CALIBER_MISMATCH');
  });

  it('normalises date separators (YYYY/MM/DD vs YYYY-MM-DD)', () => {
    const out = diffAgainstEmr({
      emrFields: { adm_date: '2024-03-15' },
      pdfFields: pdfRecord({ adm_date: '2024/03/15' }),
    });
    const d = out.find((x) => x.field_name === 'adm_date');
    expect(d).toBeUndefined();
  });

  it('handles multi-field CALIBER_MISMATCH independently', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5, abx_days: 3, primary_dx_code: 'I50.9' },
      pdfFields: pdfRecord({ days: 7, abx_days: 3, primary_dx_code: 'I50.9' }),
    });
    expect(out).toHaveLength(1);
    expect(out[0]?.field_name).toBe('days');
  });

  it('handles multiple missing fields independently (EMR has data, PDF empty)', () => {
    // When only EMR claims a field and PDF is silent, only those claimed
    // fields produce a MISSING diff. The remaining SUPPORTED_FIELDS are
    // skipped because both sides are missing (a "no claim made" situation).
    const out = diffAgainstEmr({
      emrFields: { inpatient_no: 'X1', days: 5 },
      pdfFields: pdfRecord({}),
    });
    const missing = out.filter((d) => d.diff_type === 'MISSING');
    expect(missing.length).toBe(2);
    const fields = missing.map((d) => d.field_name).sort();
    expect(fields).toEqual(['days', 'inpatient_no']);
  });
});

describe('filterByDiffType / countByDiffType helpers', () => {
  it('filterByDiffType narrows to the requested category', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5, rescue_count: -1, primary_dx_code: 'I50.9' },
      pdfFields: pdfRecord({ days: 7, rescue_count: 0, primary_dx_code: 'i50.9' }),
    });
    const range = filterByDiffType(out, 'RANGE_OVERFLOW');
    expect(range.length).toBe(1);
    expect(range[0]?.field_name).toBe('rescue_count');
  });

  it('countByDiffType returns counts for all four categories', () => {
    const out = diffAgainstEmr({
      emrFields: { days: 5, rescue_count: -1, primary_dx_code: 'I50.9' },
      pdfFields: pdfRecord({ days: 7, rescue_count: 0, primary_dx_code: 'i50.9' }),
    });
    const counts = countByDiffType(out);
    expect(counts.RANGE_OVERFLOW).toBe(1);
    expect(counts.CALIBER_MISMATCH).toBe(1);
    expect(counts.CODE_VERSION_MISMATCH).toBe(1);
    expect(counts.MISSING).toBe(0);
  });

  it('countByDiffType returns zeros when no diffs', () => {
    const counts = countByDiffType([]);
    expect(counts).toEqual({
      MISSING: 0,
      CALIBER_MISMATCH: 0,
      CODE_VERSION_MISMATCH: 0,
      RANGE_OVERFLOW: 0,
    });
  });
});

describe('structuralDiff (json-diff library)', () => {
  it('detects primitive field-level changes', () => {
    const a = { days: 5, primary_dx_code: 'I50.9' };
    const b = { days: 7, primary_dx_code: 'I50.9' };
    const result = structuralDiff(a, b);
    expect(result.changeCount).toBe(1);
    expect(result.changes[0]?.field).toBe('days');
    expect(result.byField.days?.[0]?.op).toMatch(/replace|changed/);
  });

  it('returns empty result when inputs are identical', () => {
    const a = { days: 5, primary_dx_code: 'I50.9' };
    const b = { days: 5, primary_dx_code: 'I50.9' };
    const result = structuralDiff(a, b);
    expect(result.changeCount).toBe(0);
    expect(result.changes).toEqual([]);
    expect(result.byField).toEqual({});
  });

  it('groups multiple changes by field path', () => {
    const a = { metadata: { version: '2023', locale: 'zh-CN' } };
    const b = { metadata: { version: '2024', locale: 'en-US' } };
    const result = structuralDiff(a, b);
    expect(result.changeCount).toBe(2);
    // Field paths include the parent prefix so the caller can distinguish
    // `metadata.version` from a top-level `version`.
    expect(Object.keys(result.byField).sort()).toEqual(['metadata.locale', 'metadata.version']);
    expect(result.byField['metadata.version']?.[0]?.oldValue).toBe('2023');
    expect(result.byField['metadata.version']?.[0]?.newValue).toBe('2024');
  });

  it('handles added/removed leaf fields', () => {
    const a: Record<string, unknown> = { kept: 'same', removed_field: 'gone' };
    const b: Record<string, unknown> = { kept: 'same', added_field: 'fresh' };
    const result = structuralDiff(a, b);
    expect(result.changeCount).toBe(2);
    const added = result.changes.find((c) => c.field === 'added_field');
    const removed = result.changes.find((c) => c.field === 'removed_field');
    expect(added?.op).toBe('added');
    expect(removed?.op).toBe('removed');
  });
});