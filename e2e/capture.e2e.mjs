#!/usr/bin/env node
// Capture the raw PSD2Live runtime. Intentionally skip any viewer-specific overrides.
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';

async function main() {
  const [dir, mesh, driver, output, fixed = '{}'] = process.argv.slice(2);
  if (!dir || (mesh && !(driver && output))) {
    throw new Error(
      'Usage: node capture.e2e.mjs EXPORT_WEB [MESH DRIVER NEW_DIRECTORY [FIXED_PARAMS_JSON]]'
    );
  }
  const params = JSON.parse(fixed);
  if (!params || typeof params !== 'object' || Array.isArray(params))
    throw new Error('Expected a parameter object');
  const files = new Map([
    ['/p2l.js', 'text/javascript'],
    ['/layout.p2lrt', 'application/octet-stream'],
    ['/p2l_runtime.wasm', 'application/wasm'],
  ]);
  const base = fs.realpathSync(dir);
  for (const name of files.keys()) {
    if (path.dirname(fs.realpathSync(path.join(base, name))) !== base)
      throw new Error('Unexpected export symlink');
  }
  const requireHere = createRequire(path.resolve('package.json'));
  const { chromium } = requireHere('playwright');
  const browser = await chromium.launch({ args: ['--ignore-gpu-blocklist'] });
  try {
    const page = await browser.newPage({
      viewport: { width: 640, height: 720 },
      serviceWorkers: 'block',
    });
    const origin = 'http://127.0.0.1';
    await page.route('**/*', (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === '/')
        return route.fulfill({
          contentType: 'text/html',
          body: '<canvas width="640" height="720"></canvas>',
        });
      if (!files.has(url.pathname)) return route.abort();
      return route.fulfill({
        path: path.join(base, url.pathname),
        contentType: files.get(url.pathname),
      });
    });
    await page.goto(origin);
    const info = await page.evaluate(async () => {
      const { P2LPlayer } = await import('/p2l.js');
      const p = await P2LPlayer.create(
        document.querySelector('canvas'),
        'p2l_runtime.wasm',
        'layout.p2lrt'
      );
      p.stop();
      p.behaviors(0);
      window.player = p;
      return { meshes: p.meshIds, parameters: p.parameterRanges() };
    });
    if (!mesh) {
      console.log(JSON.stringify(info, null, 2));
      return;
    }
    if (!info.meshes.includes(mesh)) throw new Error('Unknown mesh ' + mesh);
    for (const [id, v] of Object.entries(params)) {
      const range = info.parameters.find((r) => r.id === id);
      if (
        !range ||
        !Number.isFinite(v) ||
        v < range.min ||
        v > range.max ||
        id === driver ||
        id === 'ParamAngleX'
      )
        throw new Error('Invalid fixed input ' + id);
    }
    const range = info.parameters.find((r) => r.id === driver);
    const turn = info.parameters.find((r) => r.id === 'ParamAngleX');
    if (!range || range.min >= range.max || !(turn?.min < 0 && turn.max > 0))
      throw new Error('Need a valid driver and two-sided ParamAngleX');
    const { trace, png } = await page.evaluate(
      ({ mesh, range, params, turn }) => {
        const p = window.player;
        const m = p.meshIds.indexOf(mesh),
          j = p.parameters.indexOf(range.id);
        const frames = [],
          fps = 60;
        const sheet = document.createElement('canvas');
        sheet.width = 5 * 320;
        sheet.height = 360;
        const ctx = sheet.getContext('2d');
        ctx.fillStyle = '#eee8f6';
        ctx.fillRect(0, 0, sheet.width, sheet.height);
        const poses = [0, 60, 120, 180, 239];
        const input = [0, 0.9, -0.9, 0.9, 0];
        for (let i = -90; i < 240; i++) {
          const u = Math.max(i, 0) / 60,
            k = Math.floor(u);
          const w = (1 - Math.cos(Math.PI * (u - k))) / 2;
          const v = input[k] * (1 - w) + input[k + 1] * w;
          for (const [id, value] of Object.entries(params))
            p.setParameter(id, value);
          p.setParameter(turn.id, v * (v < 0 ? -turn.min : turn.max));
          p.update(1 / fps);
          if (i < 0) continue;
          const values = p.parameterValues();
          const actual = values[j];
          const driver =
            (2 * (actual - range.min)) / (range.max - range.min) - 1;
          frames.push({
            driver,
            actual,
            yaw: values[p.parameters.indexOf(turn.id)],
            vertices: Array.from(p.meshVertices(m)),
          });
          const slot = poses.indexOf(i);
          if (slot !== -1) {
            p.draw();
            ctx.drawImage(p.canvas, slot * 320, 0, 320, 360);
          }
        }
        return {
          trace: {
            fps,
            mesh,
            range,
            params,
            triangles: Array.from(p.meshes[m].indices),
            frames,
          },
          png: sheet.toDataURL().split(',')[1],
        };
      },
      { mesh, range, params, turn }
    );
    if (
      !trace.frames.some((f) => f.yaw > 0) ||
      !trace.frames.some((f) => f.yaw < 0)
    )
      throw new Error('Yaw did not reach both sides');
    fs.mkdirSync(output);
    fs.writeFileSync(path.join(output, 'trace.json'), JSON.stringify(trace));
    fs.writeFileSync(
      path.join(output, 'turns.png'),
      Buffer.from(png, 'base64')
    );
    console.log(
      mesh,
      trace.frames.length,
      'frames,',
      trace.triangles.length / 3,
      'triangles'
    );
  } finally {
    await browser.close();
  }
}
main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
