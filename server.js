// server.js (ESM - Node 24)
// Robust proxy: prefers gradio client (persistent), retries, normalizes HF output,
// falls back to HTTP endpoints, tags source ('hf-client' | 'hf-http' | 'none').
// Also supports openai model calls.

import express from 'express';
import bodyParser from 'body-parser';
import axios from 'axios';
import { Client } from '@gradio/client';

const PORT = process.env.PORT ? Number(process.env.PORT) : 3000;

const HF_SPACE = process.env.HF_SPACE || 'exoticsuryaa/llm-by-surya';
const HF_SPACE_URL = process.env.HF_SPACE_URL || ''; // optional HTTP fallback URL
const HF_TOKEN = process.env.HF_TOKEN || '';
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || '';
const DEFAULT_TIMEOUT = 30000;

const app = express();
app.use(bodyParser.json({ limit: '200kb' }));

let gradioClient = null;

// Initialize Gradio client (long-running server keeps this stable)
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

// HTTP fallback that tries common Gradio HTTP endpoints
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
        // ignore and continue
      }
    }
  }
  throw new Error('No working HF HTTP endpoint');
}

// normalize HF raw responses to a clean text string
function normalizeHfResponse(raw) {
  if (!raw) return '';
  let s = (typeof raw === 'string') ? raw : JSON.stringify(raw);

  // Normalize line endings and collapse excessive blank lines
  s = s.replace(/\r/g, '\n');
  s = s.replace(/\n{2,}/g, '\n\n');

  // Remove pure token label lines like "assistant", "user", "system", "pendingUser"
  s = s.split('\n').filter(line => {
    const t = line.trim();
    if (!t) return false;
    if (/^(assistant|user|system|enduser|pendingUser)\s*:?\s*$/i.test(t)) return false;
    return true;
  }).join('\n').trim();

  // Try to parse JSON content and pretty-print or extract string
  try {
    const maybe = JSON.parse(s);
    if (typeof maybe === 'string') return maybe.trim();
    if (typeof maybe === 'object') return JSON.stringify(maybe);
  } catch (_) {
    // not JSON — continue
  }

  // Remove stray surrounding quotes
  s = s.replace(/^"+|"+$/g, '').trim();
  return s;
}

// Health endpoint
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', hf_client_connected: !!gradioClient, timestamp: new Date().toISOString() });
});

// Main ask endpoint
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
      // --- Robust HF handling ---
      if (m === 'hf') {
        let usedSource = 'none';
        let hfText = null;
        let hfError = null;

        // 1) Try gradio client with retries (if connected)
        if (gradioClient) {
          const maxAttempts = 3;
          const baseDelay = 500; // ms
          for (let attempt = 1; attempt <= maxAttempts; attempt++) {
            try {
              const promise = gradioClient.predict('/chat', { message: query });
              const resp = await Promise.race([
                promise,
                new Promise((_, rej) => setTimeout(() => rej(new Error('gradio_predict_timeout')), 25000))
              ]);
              if (typeof resp === 'string') hfText = resp;
              else if (resp && resp.data && Array.isArray(resp.data) && resp.data.length) hfText = String(resp.data[0]);
              else hfText = typeof resp === 'string' ? resp : JSON.stringify(resp);
              hfText = normalizeHfResponse(hfText);
              usedSource = 'hf-client';
              break;
            } catch (err) {
              hfError = String(err.message || err);
              const delay = baseDelay * Math.pow(2, attempt - 1);
              await new Promise(r => setTimeout(r, delay));
            }
          }
        }

        // 2) HTTP fallback if client failed and HF_SPACE_URL present
        if (!hfText && HF_SPACE_URL) {
          try {
            const base = HF_SPACE_URL.replace(/\/+$/, '');
            const url = `${base}/run/predict`;
            const payload = { data: [ query ] };
            const headers = { 'Content-Type': 'application/json' };
            if (HF_TOKEN) headers['Authorization'] = `Bearer ${HF_TOKEN}`;
            const r = await axios.post(url, payload, { headers, timeout: 25000 });
            const d = r.data;
            if (d && Array.isArray(d.data) && d.data.length) hfText = String(d.data[0]);
            else hfText = typeof d === 'string' ? d : JSON.stringify(d);
            hfText = normalizeHfResponse(hfText);
            usedSource = 'hf-http';
          } catch (err) {
            hfError = hfError ? hfError + ' | ' + (err.message || String(err)) : String(err.message || err);
          }
        }

        // 3) Return HF result or error (tagged)
        if (hfText) {
          results.push({ model: 'hf', ok: true, text: hfText, source: usedSource });
        } else {
          results.push({ model: 'hf', ok: false, error: hfError || 'HF unavailable', source: usedSource || 'none' });
        }
        continue;
      } // end hf handling

      // --- OpenAI handler ---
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
    } // end models loop

    return res.json({ query, results, timestamp: new Date().toISOString() });
  } catch (err) {
    console.error('Unhandled error in /api/ask:', err);
    return res.status(500).json({ error: String(err.message || err) });
  }
});

// Start: initialize gradio client, then listen
initGradioClient().finally(() => {
  app.listen(PORT, () => {
    console.log(`Server running on port ${PORT}`);
  });
});
