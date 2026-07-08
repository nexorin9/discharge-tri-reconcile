# pdf-field-extract · Fastify 字段抽取微服务

`discharge-tri-reconcile` 项目衍生 P10 微服务：用 **Node.js 20 + TypeScript 5 + Fastify 4** 抽出出院小结 PDF 字段、与 EMR JSON 做字段级 diff，返回 4 类差异（MISSING / CALIBER_MISMATCH / CODE_VERSION_MISMATCH / RANGE_OVERFLOW）。

## 端点

### `GET /health`

返回当前实例运行状态：

```json
{
  "status": "ok",
  "model": "claude-sonnet-4-6",
  "offline_mode": true,
  "uptime_seconds": 3
}
```

### `POST /extract-diff`

请求体（两种形式）：

**(1) JSON-only**（offline / replay）：
```json
{
  "emr_fields": {
    "inpatient_no": "EXAMPLE-001",
    "days": 5,
    "primary_dx_code": "I50.9"
  },
  "pdf_fields": {
    "inpatient_no": "EXAMPLE-001",
    "days": 7,
    "primary_dx_code": "I50.9"
  }
}
```

**(2) multipart/form-data**：`pdf` 文件 + `json` 字段（嵌入上述 JSON）。

响应体：
```json
{
  "diff_id": "1f2e3d4a-a1b2",
  "diffs": [
    {
      "field_name": "days",
      "pdf_value": 7,
      "emr_value": 5,
      "diff_type": "CALIBER_MISMATCH",
      "confidence": 0.85,
      "message": "days differs: pdf=7 vs emr=5."
    }
  ],
  "total_fields": 8,
  "diff_count": 1,
  "used_llm": false,
  "model_name": null,
  "generated_at": "2026-07-08T05:30:00.000Z"
}
```

## 环境变量

| 名称 | 默认值 | 说明 |
|------|--------|------|
| `PORT` | `8080` | HTTP 端口 |
| `HOST` | `0.0.0.0` | HTTP host |
| `API_KEY` | （空） | Anthropic API Key；缺省进入离线模式 |
| `MODEL_NAME` | `claude-sonnet-4-6` | 调用的模型名 |
| `OFFLINE_MODE` | `true` | `true` / `1` 时跳过 LLM，启用正则兜底 |
| `LOG_LEVEL` | `info` | Fastify 日志级别 |

## 本地开发

```bash
npm install
npm run dev          # tsx watch 自动重启
npm test             # vitest 单测
npm run build        # tsc -> dist/
npm start            # node dist/server.js
```

## curl 示例

```bash
# 健康检查
curl -sS http://localhost:8080/health

# 字段级 diff（JSON-only 模式）
curl -sS -X POST -H "Content-Type: application/json" \
  -d '{
    "pdf_fields": {"inpatient_no": "EXAMPLE-001", "days": 7},
    "emr_fields":  {"inpatient_no": "EXAMPLE-001", "days": 5}
  }' \
  http://localhost:8080/extract-diff
```

## 与主 CLI 的衔接

返回的 `diff_id` 可被 P7 `reconcile` CLI 管线作为字段级 diff 来源写入
`audit.log`；`diffs[]` 中每个字段含 `confidence` 与 `message`，方便与
Python 端 `discharge_tri_reconcile/reconcile/diff_classifier.py` 的 4 类差异
做一致性比对。

## License

MIT
