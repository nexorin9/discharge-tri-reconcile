/**
 * Zod schema boundary tests.
 */

import { describe, it, expect } from 'vitest';
import {
  extractDiffRequestSchema,
  diffResponseSchema,
  healthResponseSchema,
  SUPPORTED_FIELDS,
} from '../src/schema.js';

describe('extractDiffRequestSchema', () => {
  it('rejects fully-empty body', () => {
    const r = extractDiffRequestSchema.safeParse({});
    expect(r.success).toBe(false);
  });

  it('accepts pdf_fields only', () => {
    const r = extractDiffRequestSchema.safeParse({ pdf_fields: { days: 1 } });
    expect(r.success).toBe(true);
  });

  it('accepts emr_fields only', () => {
    const r = extractDiffRequestSchema.safeParse({ emr_fields: { days: 1 } });
    expect(r.success).toBe(true);
  });

  it('rejects invalid vendor enum', () => {
    const r = extractDiffRequestSchema.safeParse({
      pdf_fields: { days: 1 },
      vendor: 'zzz',
    });
    expect(r.success).toBe(false);
  });
});

describe('diffResponseSchema', () => {
  it('accepts a fully populated response', () => {
    const r = diffResponseSchema.safeParse({
      diff_id: 'abc-123',
      diffs: [],
      total_fields: 8,
      diff_count: 0,
      used_llm: false,
      model_name: null,
      generated_at: '2026-07-08T00:00:00Z',
    });
    expect(r.success).toBe(true);
  });

  it('rejects confidence > 1', () => {
    const r = diffResponseSchema.safeParse({
      diff_id: 'abc',
      diffs: [
        {
          field_name: 'days',
          diff_type: 'CALIBER_MISMATCH',
          confidence: 1.5,
          message: 'x',
        },
      ],
      total_fields: 1,
      diff_count: 1,
      used_llm: false,
      model_name: null,
      generated_at: '2026-07-08T00:00:00Z',
    });
    expect(r.success).toBe(false);
  });
});

describe('healthResponseSchema', () => {
  it('accepts ok status', () => {
    const r = healthResponseSchema.safeParse({
      status: 'ok',
      model: 'claude-sonnet-4-6',
      offline_mode: true,
      uptime_seconds: 0,
    });
    expect(r.success).toBe(true);
  });

  it('rejects non-ok status', () => {
    const r = healthResponseSchema.safeParse({
      status: 'degraded',
      model: 'x',
      offline_mode: true,
      uptime_seconds: 0,
    });
    expect(r.success).toBe(false);
  });
});

describe('SUPPORTED_FIELDS', () => {
  it('exposes the canonical 8-field set', () => {
    expect(SUPPORTED_FIELDS).toEqual([
      'inpatient_no',
      'adm_date',
      'dis_date',
      'primary_dx_code',
      'surgery_code',
      'rescue_count',
      'days',
      'abx_days',
    ]);
  });
});
