/**
 * TruthLens — Zero-Dependency Frontend Build Script for Vercel
 *
 * 1. Generates js/env-config.js from TRUTHLENS_API_URL (empty = same-origin /api/*).
 * 2. Copies only static frontend assets (index.html, css/, js/) into public/
 *    so Vercel CDN serves the frontend without exposing backend source files.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const publicDir = path.join(rootDir, 'public');

const apiUrl = (process.env.TRUTHLENS_API_URL || '').trim().replace(/\/+$/, '');
const envConfigContent =
  `// Generated at build time by scripts/build.mjs\n` +
  `window.TRUTHLENS_API_URL = ${JSON.stringify(apiUrl)};\n`;

// Update root js/env-config.js
fs.writeFileSync(path.join(rootDir, 'js', 'env-config.js'), envConfigContent, 'utf8');

// Clean and rebuild public/ output directory
fs.rmSync(publicDir, { recursive: true, force: true });
fs.mkdirSync(publicDir, { recursive: true });

fs.copyFileSync(path.join(rootDir, 'index.html'), path.join(publicDir, 'index.html'));
fs.cpSync(path.join(rootDir, 'css'), path.join(publicDir, 'css'), { recursive: true });
fs.cpSync(path.join(rootDir, 'js'), path.join(publicDir, 'js'), { recursive: true });

console.log(
  `TruthLens frontend built -> public/ (TRUTHLENS_API_URL=${apiUrl ? apiUrl : '<same-origin /api/*>'})`
);
