/**
 * Dedicated /health endpoint tests (Phase 4 Task 32, "M4-5 Node Dockerfile +
 * README API 文档 + 服务可独立部署"). Complements server.test.ts with a focused
 * suite suitable for Docker healthcheck validation: every call must return
 * HTTP 200, conform to healthResponseSchema, and expose the model /
 * offline_mode fields the operator needs to confirm the container is alive.
 *
 * Rationale for a separate file: the docker-compose healthcheck invokes
 *   `wget -q -O - http://127.0.0.1:8080/health`
 * and the Dockerfile `HEALTHCHECK` directive does the same. If the
 * endpoint regresses (e.g. accidentally responds 503, or the schema drifts),
 * the container will be marked unhealthy. This file pins the contract that
 * the orchestrator depends on.
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import type { FastifyInstance } from 'fastify';
import { buildServer } from '../src/server.js';
import { healthResponseSchema } from '../src/schema.js';

let app: FastifyInstance;

beforeAll(async () => {
  app = await buildServer({ logger: false, injectedAnthropic: null });
  await app.ready();
});

afterAll(async () => {
  await app.close();
});

describe('healthcheck — /health contract', () => {
  it('returns HTTP 200', async () => {
    const res = await app.inject({ method: 'GET', url: '/health' });
    expect(res.statusCode).toBe(200);
  });

  it('parses cleanly against healthResponseSchema (status=ok, model, offline_mode, uptime_seconds)', async () => {
    const res = await app.inject({ method: 'GET', url: '/health' });
    expect(res.statusCode).toBe(200);
    const body = JSON.parse(res.body);
    const parsed = healthResponseSchema.safeParse(body);
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.status).toBe('ok');
      expect(typeof parsed.data.model).toBe('string');
      expect(parsed.data.model.length).toBeGreaterThan(0);
      expect(typeof parsed.data.offline_mode).toBe('boolean');
      expect(parsed.data.uptime_seconds).toBeGreaterThanOrEqual(0);
    }
  });

  it('exposes an X-Request-Id header (operator log correlation)', async () => {
    const res = await app.inject({ method: 'GET', url: '/health' });
    const header = res.headers['x-request-id'];
    expect(header).toBeTruthy();
    expect(typeof header).toBe('string');
  });

  it('reports non-negative uptime_seconds across two consecutive calls', async () => {
    const first = await app.inject({ method: 'GET', url: '/health' });
    const firstBody = JSON.parse(first.body);
    // Small wait to ensure process.uptime() advances.
    await new Promise((resolve) => setTimeout(resolve, 25));
    const second = await app.inject({ method: 'GET', url: '/health' });
    const secondBody = JSON.parse(second.body);
    expect(typeof firstBody.uptime_seconds).toBe('number');
    expect(typeof secondBody.uptime_seconds).toBe('number');
    expect(secondBody.uptime_seconds).toBeGreaterThanOrEqual(firstBody.uptime_seconds);
  });

  it('serves /health even when /extract-diff would reject — endpoint is unauthenticated', async () => {
    // POST /extract-diff with an empty body would 400, but GET /health must
    // always succeed without any input — this is the docker healthcheck
    // contract.
    const bad = await app.inject({
      method: 'POST',
      url: '/extract-diff',
      headers: { 'content-type': 'application/json' },
      payload: {},
    });
    expect(bad.statusCode).toBe(400);
    const good = await app.inject({ method: 'GET', url: '/health' });
    expect(good.statusCode).toBe(200);
  });

  it('honours a custom X-Request-Id for distributed tracing', async () => {
    const customId = 'hc-trace-12345';
    const res = await app.inject({
      method: 'GET',
      url: '/health',
      headers: { 'x-request-id': customId },
    });
    expect(res.headers['x-request-id']).toBe(customId);
  });
});