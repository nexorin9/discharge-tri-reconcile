/**
 * Configuration loader for the pdf-field-extract service.
 *
 * Reads from environment variables (with sensible defaults) so deployment
 * artefacts can override behaviour without code edits.
 */

import { z } from 'zod';

const envSchema = z.object({
  PORT: z
    .string()
    .default('8080')
    .transform((s) => parseInt(s, 10))
    .pipe(z.number().int().positive()),
  HOST: z.string().default('0.0.0.0'),
  API_KEY: z.string().optional().default(''),
  MODEL_NAME: z.string().default('claude-sonnet-4-6'),
  OFFLINE_MODE: z
    .string()
    .default('true')
    .transform((s) => s.toLowerCase() === 'true' || s === '1'),
  LOG_LEVEL: z
    .enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace'])
    .default('info'),
});

export type ServiceConfig = z.infer<typeof envSchema>;

export function loadConfig(env: Record<string, string | undefined> = process.env): ServiceConfig {
  const parsed = envSchema.safeParse(env);
  if (!parsed.success) {
    // Fall back to defaults rather than crashing; log the issue.
    // eslint-disable-next-line no-console
    console.error(
      '[config] environment validation failed, using defaults:',
      parsed.error.flatten().fieldErrors,
    );
    return envSchema.parse({});
  }
  return parsed.data;
}

export function isLlmUsable(cfg: ServiceConfig): boolean {
  return !cfg.OFFLINE_MODE && cfg.API_KEY.length > 0;
}
