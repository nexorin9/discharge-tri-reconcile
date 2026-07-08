/**
 * Zod schemas for the pdf-field-extract service.
 *
 * Request: accepts an EMR JSON snapshot plus the canonical field set we want
 * to extract (or compare) against. Field-level diff is returned in
 * `DiffResponse`.
 *
 * Why: Keep request/response strictly typed at the boundary so the upstream
 * P7 (main CLI) or downstream consumers can rely on the shape; mismatches
 * surface as 400s rather than runtime errors deep in the field-extraction
 * pipeline.
 */

import { z } from 'zod';

/** Allowed field names for the discharge-summary extractor. */
export const SUPPORTED_FIELDS = [
  'inpatient_no',
  'adm_date',
  'dis_date',
  'primary_dx_code',
  'surgery_code',
  'rescue_count',
  'days',
  'abx_days',
] as const;

export type SupportedField = (typeof SUPPORTED_FIELDS)[number];

const fieldRecordSchema = z
  .record(z.union([z.string(), z.number(), z.null()]))
  .refine(
    (rec) => Object.keys(rec).length > 0,
    'emr_fields must contain at least one field',
  );

/**
 * Request body for POST /extract-diff.
 *
 * Either a PDF is supplied (multipart) with optional `emr_fields`, OR an
 * already-extracted `pdf_fields` record is supplied (offline / replay path).
 * At least one of `pdf_fields` or a PDF upload must be present.
 */
export const extractDiffRequestSchema = z
  .object({
    emr_fields: fieldRecordSchema.optional(),
    pdf_fields: fieldRecordSchema.optional(),
    vendor: z.enum(['a', 'b', 'c', 'default']).optional(),
    model_name: z.string().min(1).optional(),
    offline_mode: z.boolean().optional(),
  })
  .refine(
    (req) =>
      req.pdf_fields !== undefined || req.emr_fields !== undefined,
    'At least one of pdf_fields or emr_fields must be provided',
  );

export type ExtractDiffRequest = z.infer<typeof extractDiffRequestSchema>;

/** Single field-level diff entry. */
export const diffEntrySchema = z.object({
  field_name: z.string(),
  pdf_value: z.union([z.string(), z.number(), z.null()]).optional(),
  emr_value: z.union([z.string(), z.number(), z.null()]).optional(),
  diff_type: z.enum([
    'MISSING',
    'CALIBER_MISMATCH',
    'CODE_VERSION_MISMATCH',
    'RANGE_OVERFLOW',
  ]),
  confidence: z.number().min(0).max(1),
  message: z.string(),
});

export type DiffEntry = z.infer<typeof diffEntrySchema>;

/** Response body for POST /extract-diff. */
export const diffResponseSchema = z.object({
  diff_id: z.string().min(1),
  diffs: z.array(diffEntrySchema),
  total_fields: z.number().int().nonnegative(),
  diff_count: z.number().int().nonnegative(),
  used_llm: z.boolean(),
  model_name: z.string().nullable(),
  generated_at: z.string().min(1),
});

export type DiffResponse = z.infer<typeof diffResponseSchema>;

/** Response body for GET /health. */
export const healthResponseSchema = z.object({
  status: z.literal('ok'),
  model: z.string(),
  offline_mode: z.boolean(),
  uptime_seconds: z.number().nonnegative(),
});

export type HealthResponse = z.infer<typeof healthResponseSchema>;
