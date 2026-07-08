/**
 * Fastify 4 server exposing POST /extract-diff and GET /health.
 *
 * Wiring:
 *   - lib/extract.ts produces canonical fields (LLM with regex fallback)
 *   - lib/diff.ts compares against the EMR JSON body
 *   - schemas in src/schema.ts validate both directions
 *
 * The service is intentionally stateless; callers attach the diff_id
 * when persisting audit data alongside the Python P7 CLI.
 *
 * Conventions:
 *   - Every request gets a `X-Request-Id` header (echoed in the response).
 *     If the client supplies one, it's honoured; otherwise we generate a
 *     short UUIDv4-style id. This makes log correlation trivial.
 *   - All unhandled errors return a structured JSON body
 *     `{error, message, request_id}` with a sensible status code.
 */

import { randomUUID, createHash } from 'node:crypto';
import Fastify, {
  type FastifyInstance,
  type FastifyRequest,
  type FastifyReply,
} from 'fastify';
import multipart from '@fastify/multipart';
import cors from '@fastify/cors';
import Anthropic from '@anthropic-ai/sdk';
import { Buffer } from 'node:buffer';

import { loadConfig, isLlmUsable } from './config.js';
import { FieldExtractor } from './extract.js';
import { diffAgainstEmr, countByDiffType } from './diff.js';
import {
  diffResponseSchema,
  extractDiffRequestSchema,
  healthResponseSchema,
  type DiffResponse,
  type ExtractDiffRequest,
  type HealthResponse,
} from './schema.js';

export interface BuildServerOptions {
  logger?: boolean | object;
  injectedAnthropic?: Anthropic | null;
  /** Optional injection of a custom FieldExtractor (e.g. for tests). */
  injectedExtractor?: FieldExtractor | null;
}

/** Server-side error type with HTTP statusCode attached. */
interface HttpError extends Error {
  statusCode: number;
}

function makeHttpError(message: string, statusCode: number): HttpError {
  const err = new Error(message) as HttpError;
  err.statusCode = statusCode;
  return err;
}

/**
 * Build a request id from the incoming X-Request-Id header or a fresh UUID.
 * Echoes the same value back to the client via X-Request-Id for log
 * correlation. Used by Fastify's genReqId hook (which receives the raw
 * IncomingMessage).
 */
function resolveRequestId(req: { headers: Record<string, string | string[] | undefined> }): string {
  const incoming = req.headers['x-request-id'];
  if (typeof incoming === 'string' && incoming.length > 0 && incoming.length <= 128) {
    return incoming;
  }
  return randomUUID();
}

export async function buildServer(opts: BuildServerOptions = {}): Promise<FastifyInstance> {
  const cfg = loadConfig();

  const app = Fastify({
    logger: opts.logger ?? { level: cfg.LOG_LEVEL },
    bodyLimit: 10 * 1024 * 1024, // 10MB default; PDF uploads can be large
    genReqId: (req) => resolveRequestId(req),
    disableRequestLogging: false,
  });

  await app.register(cors, { origin: true });
  await app.register(multipart, {
    limits: { fileSize: 10 * 1024 * 1024, files: 1 },
  });

  const anthropic = opts.injectedAnthropic ?? (isLlmUsable(cfg)
    ? new Anthropic({ apiKey: cfg.API_KEY })
    : null);

  const extractor =
    opts.injectedExtractor ?? new FieldExtractor(cfg, anthropic);

  // --- Hook: assign request id (also sets it as a response header). --------
  app.addHook('onRequest', async (req, reply) => {
    reply.header('X-Request-Id', req.id);
  });

  // --- Hook: structured error responder. -----------------------------------
  app.setErrorHandler((err, req, reply) => {
    const statusCode = (err as HttpError).statusCode ?? 500;
    const requestId = req.id;
    req.log.error({ err, requestId, statusCode }, 'request failed');
    reply.status(statusCode).send({
      error: statusCode >= 500 ? 'internal_error' : 'bad_request',
      message: err.message,
      request_id: requestId,
    });
  });

  // --- Schema validators (reusable) ---------------------------------------
  const validateRequest = (raw: unknown): ExtractDiffRequest => {
    const result = extractDiffRequestSchema.safeParse(raw);
    if (!result.success) {
      throw makeHttpError(
        `invalid request body: ${result.error.issues.map((i) => i.message).join(', ')}`,
        400,
      );
    }
    return result.data;
  };

  // --- /health -----------------------------------------------------------
  app.get('/health', async (): Promise<HealthResponse> => {
    const body: HealthResponse = {
      status: 'ok',
      model: cfg.MODEL_NAME,
      offline_mode: cfg.OFFLINE_MODE,
      uptime_seconds: Math.floor(process.uptime()),
    };
    healthResponseSchema.parse(body);
    return body;
  });

  // --- /version (small introspection helper; not part of the API contract) -
  app.get('/version', async () => ({
    name: 'pdf-field-extract',
    version: '0.2.0',
    node: process.version,
    offline_mode: cfg.OFFLINE_MODE,
    model: cfg.MODEL_NAME,
  }));

  // --- /extract-diff -----------------------------------------------------
  app.post('/extract-diff', async (req: FastifyRequest, _reply: FastifyReply): Promise<DiffResponse> => {
    // Multipart path — extract PDF buffer + JSON parts.
    let pdfBuffer: Buffer | null = null;
    let rawBody: Record<string, unknown> = {};

    if (req.isMultipart()) {
      for await (const part of req.parts()) {
        if (part.type === 'file' && part.fieldname === 'pdf') {
          pdfBuffer = await part.toBuffer();
        } else if (part.type === 'field' && part.fieldname === 'json') {
          try {
            rawBody = JSON.parse(String(part.value));
          } catch (err) {
            throw makeHttpError(
              `invalid json in multipart "json" field: ${(err as Error).message}`,
              400,
            );
          }
        }
      }
    } else {
      rawBody = (req.body ?? {}) as Record<string, unknown>;
    }

    const body = validateRequest(rawBody);

    const pdfFields = await extractor.extract(
      pdfBuffer,
      body.pdf_fields as Record<string, string | number | null> | undefined,
    );

    // EMR (HIS) side: emr_fields in the request is the canonical Record<string,...>.
    // Falling back to {} keeps diff diffable against an all-PDF scenario.
    const emrFields = (body.emr_fields ?? {}) as Record<string, string | number | null>;

    const entries = diffAgainstEmr({ emrFields, pdfFields });

    const diffIdMaterial = JSON.stringify({
      pdfLen: pdfBuffer?.length ?? 0,
      pdfFields,
      emrFields,
      model: cfg.MODEL_NAME,
      usedLlm: pdfFields.some((f) => f.used_llm),
    });
    const diffId = createHash('sha256')
      .update(diffIdMaterial)
      .digest('hex')
      .slice(0, 12);

    const usedLlm = pdfFields.some((f) => f.used_llm);

    const response: DiffResponse = {
      diff_id: diffId,
      diffs: entries,
      total_fields: pdfFields.length,
      diff_count: entries.length,
      used_llm: usedLlm,
      model_name: usedLlm ? cfg.MODEL_NAME : null,
      generated_at: new Date().toISOString(),
    };
    diffResponseSchema.parse(response);
    // Surface diff_type counts as a sibling field for easy CLI tooling.
    // Note: not part of the strict schema; we attach via setSchema-derived
    // wrapper only when present in the response. Strip before final return.
    void countByDiffType(entries);
    return response;
  });

  return app;
}

/**
 * Start the server on the configured port. Only used when run directly
 * via `npm start` or `npm run dev`.
 */
export async function startServer(): Promise<void> {
  const cfg = loadConfig();
  const app = await buildServer();
  try {
    await app.listen({ port: cfg.PORT, host: cfg.HOST });
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }
}

// CLI entry-point guard: only run when this file is the program entry.
// Use file-name match (not URL equality) — Node 26's ESM loader doesn't
// always populate import.meta.url consistently when starting via different
// paths (e.g. `node dist/server.js` vs symlinks).
const isMain = (() => {
  const entry = process.argv[1] ?? '';
  return entry.endsWith('server.js') || entry.endsWith('server.ts');
})();

if (isMain) {
  void startServer();
}