# syntax=docker/dockerfile:1.7
# Two-stage build for pdf-field-extract (Fastify 4 micro-service).
# Stage 1: build TypeScript → dist/.
# Stage 2: runtime image with only production deps + dist/.

ARG NODE_VERSION=20.18.0

# ---------- builder --------------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS builder
WORKDIR /app

# Install all deps (including devDeps) for the build.
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi

# Copy sources and run the build.
COPY tsconfig.json tsconfig.tests.json vitest.config.ts ./
COPY src ./src
RUN npm run build

# ---------- runtime --------------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS runtime
WORKDIR /app

# Run as non-root for safer container defaults.
RUN addgroup -S app && adduser -S app -G app

# Copy only production deps + built artefacts.
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --omit=dev; else npm install --omit=dev; fi

COPY --from=builder /app/dist ./dist

USER app

ENV NODE_ENV=production \
    PORT=8080 \
    HOST=0.0.0.0 \
    LOG_LEVEL=info \
    OFFLINE_MODE=true \
    MODEL_NAME=claude-sonnet-4-6

EXPOSE 8080

# Default offline mode so the container starts cleanly without an API key.
# Override OFFLINE_MODE=false and provide API_KEY at runtime for LLM path.

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=10s \
  CMD wget -q -O - http://127.0.0.1:${PORT}/health || exit 1

CMD ["node", "dist/server.js"]