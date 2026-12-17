// Small Express server for local development and for testing on a phone over Wi-Fi.
// Phones only allow camera access on HTTPS (or localhost), so pass a certificate:
//   HTTPS_KEY=key.pem HTTPS_CERT=cert.pem npm start   (e.g. made with `mkcert <your-lan-ip>`)
import express from 'express';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.PORT) || 8080;
const app = express();

app.use((req, res, next) => {
  if (req.path.endsWith('.onnx')) res.setHeader('Cache-Control', 'public, max-age=604800');
  next();
});
app.use(express.static(root, { extensions: ['html'], index: 'index.html' }));
app.get('/healthz', (_req, res) => res.json({ ok: true }));

const tls = process.env.HTTPS_KEY && process.env.HTTPS_CERT
  ? { key: fs.readFileSync(process.env.HTTPS_KEY), cert: fs.readFileSync(process.env.HTTPS_CERT) }
  : null;
const server = tls ? https.createServer(tls, app) : http.createServer(app);

server.listen(port, '0.0.0.0', () => {
  const scheme = tls ? 'https' : 'http';
  console.log(`Serving on ${scheme}://localhost:${port}`);
  for (const nets of Object.values(os.networkInterfaces())) {
    for (const n of nets ?? []) {
      if (n.family === 'IPv4' && !n.internal) console.log(`  on your network: ${scheme}://${n.address}:${port}`);
    }
  }
});
