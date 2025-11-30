// server.js (ESM - Node 24)
import express from 'express';
import bodyParser from 'body-parser';
import axios from 'axios';
import { Client } from '@gradio/client';

const PORT = process.env.PORT ? Number(process.env.PORT) : 3000;

const HF_SPACE = process.env.HF_SPACE || 'exoticsuryaa/llm-by-surya'; // owner/space
const HF_SPACE_URL = process.env.HF_SPACE_URL || ''; // optional HTTP fallback URL e.g., https://...hf.space
const HF_TOKEN = process.env.HF_TOKEN || ''; // hf_xxx (private spaces only)
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || '';
const DEFAULT_TIMEOUT = 30000;

const app = express();
app.use(bodyParser.json({ limit: '200kb' }));

let gradioClient = null;

async function initGradioClient() {
  try {
    if (HF_TOKEN) process.env.HF_TOKEN = HF_TOKEN;
    console.log('Connecting to Gradio Space', HF_SPACE);
    gradioClient = await Client.connect(HF_SPACE);
    console.log('Connected to Gradio space!');
  } catch (err) {
    console.error('Failed to connect Gradio client on startup:', err.message || err);
    gradioClient = null;
  }
}

async function callHfHttpFallback(query) {
  if (!HF_SPACE_URL) throw new Error('HF_SPACE_URL not configured for HTTP fallback');

  const base = HF_SPACE_URL.replace(/\/+$/, '');
  const endpoints = [
    `${base}/run/predict`,
    `${base}/api/predict`,
    `${base}/predict`
  ];
  const payloads = [
    { data: [ query ] },
    { data: [ query ], fn_index: 0 },
    { input: query },
    { inputs: query },
    { message: query },
    { text: query }
  ];

  const headers = { 'Content-Type': 'application/json' };
  if (HF_TOKEN) headers['Authorization'] = `Bearer ${HF_TOKEN}`;

  for (const url of endpoints) {
    for (const payload of payloads) {
      try {
        const r = await axios.post(url, payload, { headers, timeout: DEFAULT_TIMEOUT });
        const d = r.data;
        if (d && Array.isArray(d.data) && d.data.length) return String(d.data[0]);
        if (d && typeof d.data === 'string') return d.data;
        if (typeof d === 'string') return d;
        return JSON.stringify(d);
      } catch (err) {
        // continue trying other endpoints
      }
    }
  }
  throw new Error('No working HF HTTP endpoint');
}

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', hf_client_connected: !!gradioClient, timestamp: new Date().toISOString() });
});

app.post('/api/ask', async (req, res) => {
  try {
    const body = req.body || {};
    const query = body.query || body.prompt || (body.message ? body.message : null);
    if (!query || typeof query !== 'string') {
      return res.status(400).json({ error: 'Missing "query" string in request body' });
    }
    const models = Array.isArray(body.models) && body.models.length ? body.models : ['hf'];

    const results = [];
    for (const m of models) {
      if (m === 'hf') {
        // Prefer gradio client if connected
        if (gradioClient) {
          try {
            const r = await gradioClient.predict('/chat', { message: query });
            let text;
            if (typeof r === 'string') text = r;
            else if (r && r.data && Array.isArray(r.data) && r.data.length) text = String(r.data[0]);
            else text = JSON.stringify(r);
            results.push({ model: 'hf', ok: true, text });
            continue;
          } catch (err) {
            console.warn('gradio client predict failed, falling back to HTTP:', err.message || err);
          }
        }
        // HTTP fallback
        try {
          const text = await callHfHttpFallback(query);
          results.push({ model: 'hf', ok: true, text });
          continue;
        } catch (err) {
          results.push({ model: 'hf', ok: false, error: String(err.message || err) });
          continue;
        }
      }

      if (m === 'openai') {
        if (!OPENAI_API_KEY) {
          results.push({ model: 'openai', ok: false, error: 'OPENAI_API_KEY not set' });
          continue;
        }
        try {
          const r = await axios.post('https://api.openai.com/v1/chat/completions', {
            model: process.env.OPENAI_MODEL || 'gpt-4o-mini',
            messages: [{ role: 'user', content: query }],
            max_tokens: 512
          }, {
            headers: { Authorization: `Bearer ${OPENAI_API_KEY}`, 'Content-Type': 'application/json' },
            timeout: DEFAULT_TIMEOUT
          });
          const text = r.data?.choices?.[0]?.message?.content ?? JSON.stringify(r.data);
          results.push({ model: 'openai', ok: true, text });
        } catch (err) {
          const resp = err.response;
          results.push({ model: 'openai', ok: false, error: resp ? JSON.stringify(resp.data) : String(err.message || err) });
        }
        continue;
      }

      // Unknown model
      results.push({ model: m, ok: false, error: 'unknown model' });
    }

    return res.json({ query, results, timestamp: new Date().toISOString() });
  } catch (err) {
    console.error('Unhandled error in /api/ask:', err);
    return res.status(500).json({ error: String(err.message || err) });
  }
});

// Start server after attempting to init gradio client
initGradioClient().finally(() => {
  app.listen(PORT, () => {
    console.log(`Server running on port ${PORT}`);
  });
});
