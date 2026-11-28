import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function percentileLinear(samples, q) {
  const sorted = [...samples].sort((a, b) => a - b);
  const idx = (sorted.length - 1) * q;
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

test('benchmark evidence and demo/data.json recompute identically from published raw samples', () => {
  const evidenceText = readFileSync('docs/benchmark-evidence-0.3.0.json', 'utf8');
  const demoDataText = readFileSync('demo/data.json', 'utf8');
  assert.doesNotMatch(evidenceText, /\b[A-Z]:[\\/]|\\Users\\|miniconda3/i);
  assert.doesNotMatch(demoDataText, /\b[A-Z]:[\\/]|\\Users\\|miniconda3/i);

  const evidence = JSON.parse(evidenceText);
  const demoData = JSON.parse(demoDataText);

  for (const profile of demoData.profiles) {
    const samples = profile.samplesFirstPcm;
    assert.ok(Array.isArray(samples) && samples.length >= 20, `${profile.id} samplesFirstPcm`);
    assert.equal(profile.sampleCount, samples.length, `${profile.id} sampleCount`);
    const p50 = percentileLinear(samples, 0.5);
    const p95 = percentileLinear(samples, 0.95);
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    assert.ok(Math.abs(profile.firstPcmP50 - p50) <= 0.02, `${profile.id} p50 ${profile.firstPcmP50} vs ${p50}`);
    assert.ok(Math.abs(profile.firstPcmP95 - p95) <= 0.02, `${profile.id} p95 ${profile.firstPcmP95} vs ${p95}`);
    assert.ok(Math.abs(profile.firstPcmMin - min) <= 0.02, `${profile.id} min ${profile.firstPcmMin} vs ${min}`);
    assert.ok(Math.abs(profile.firstPcmMax - max) <= 0.02, `${profile.id} max ${profile.firstPcmMax} vs ${max}`);

    const evProfile = evidence.gpuProfiles[profile.id];
    assert.ok(evProfile, `evidence missing ${profile.id}`);
    assert.equal(evProfile.sampleCount, samples.length);
    assert.deepEqual(evProfile.firstPcmMs.samples, samples);
    assert.equal(evProfile.firstPcmMs.p50, profile.firstPcmP50);
    assert.equal(evProfile.firstPcmMs.p95, profile.firstPcmP95);
    assert.equal(evProfile.firstPcmMs.min, profile.firstPcmMin);
    assert.equal(evProfile.firstPcmMs.max, profile.firstPcmMax);
  }

  assert.ok(Array.isArray(demoData.igpuProfiles) && demoData.igpuProfiles.length >= 3, 'demo/data.json igpuProfiles present');
  assert.ok(Array.isArray(demoData.igpuOptimizations) && demoData.igpuOptimizations.length >= 4, 'demo/data.json igpuOptimizations present');
  for (const profile of demoData.igpuProfiles) {
    const samples = profile.samplesFirstPcm;
    assert.ok(Array.isArray(samples) && samples.length >= 9, `${profile.id} samplesFirstPcm`);
    assert.equal(profile.sampleCount, samples.length, `${profile.id} sampleCount`);
    assert.equal(profile.dgpuVramMiB, 0, `${profile.id} dgpuVramMiB must be 0`);
    const p50 = percentileLinear(samples, 0.5);
    const p95 = percentileLinear(samples, 0.95);
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    assert.ok(Math.abs(profile.firstPcmP50 - p50) <= 0.02, `${profile.id} p50 ${profile.firstPcmP50} vs ${p50}`);
    assert.ok(Math.abs(profile.firstPcmP95 - p95) <= 0.02, `${profile.id} p95 ${profile.firstPcmP95} vs ${p95}`);
    assert.ok(Math.abs(profile.firstPcmMin - min) <= 0.02, `${profile.id} min ${profile.firstPcmMin} vs ${min}`);
    assert.ok(Math.abs(profile.firstPcmMax - max) <= 0.02, `${profile.id} max ${profile.firstPcmMax} vs ${max}`);

    const evIgpu = evidence.igpuProfiles?.[profile.id];
    assert.ok(evIgpu, `evidence missing igpu profile ${profile.id}`);
    assert.equal(evIgpu.sampleCount, samples.length);
    assert.deepEqual(evIgpu.firstPcmMs.samples, samples);
    assert.equal(evIgpu.firstPcmMs.p50, profile.firstPcmP50);
    assert.equal(evIgpu.firstPcmMs.p95, profile.firstPcmP95);
  }

  assert.ok(Array.isArray(demoData.cpuProfiles) && demoData.cpuProfiles.length >= 2, 'demo/data.json cpuProfiles present');
  for (const profile of demoData.cpuProfiles) {
    const samples = profile.samplesFirstPcm;
    assert.ok(Array.isArray(samples) && samples.length >= 4, `${profile.id} samplesFirstPcm`);
    assert.equal(profile.sampleCount, samples.length, `${profile.id} sampleCount`);
    const p50 = percentileLinear(samples, 0.5);
    const p95 = percentileLinear(samples, 0.95);
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    assert.ok(Math.abs(profile.firstPcmMs - p50) <= 0.05, `${profile.id} firstPcmMs ${profile.firstPcmMs} vs p50 ${p50}`);
    assert.ok(Math.abs(profile.firstPcmP50 - p50) <= 0.02, `${profile.id} p50 ${profile.firstPcmP50} vs ${p50}`);
    assert.ok(Math.abs(profile.firstPcmP95 - p95) <= 0.02, `${profile.id} p95 ${profile.firstPcmP95} vs ${p95}`);
    assert.ok(Math.abs(profile.firstPcmMin - min) <= 0.02, `${profile.id} min ${profile.firstPcmMin} vs ${min}`);
    assert.ok(Math.abs(profile.firstPcmMax - max) <= 0.02, `${profile.id} max ${profile.firstPcmMax} vs ${max}`);

    const evCpu = evidence.cpuProfiles?.[profile.id];
    assert.ok(evCpu, `evidence missing cpu profile ${profile.id}`);
    assert.equal(evCpu.sampleCount, samples.length);
    assert.deepEqual(evCpu.firstPcmMs.samples, samples);
    assert.equal(evCpu.firstPcmMs.p50, profile.firstPcmP50);
    assert.equal(evCpu.firstPcmMs.p95, profile.firstPcmP95);
    assert.equal(evCpu.warmFirstPcmMs, profile.firstPcmMs);
  }
});

test('demo/index.html EMBEDDED_DATA stays synced with demo/data.json, parses cleanly, and avoids overclaimed labels', () => {
  const html = readFileSync('demo/index.html', 'utf8');
  assert.doesNotMatch(html, /\b[A-Z]:[\\/]|\\Users\\|miniconda3/i);
  const demoData = JSON.parse(readFileSync('demo/data.json', 'utf8'));
  const m = html.match(/const EMBEDDED_DATA = (\{[\s\S]*?\n    \});/);
  assert.ok(m, 'EMBEDDED_DATA block present in demo/index.html');
  const embedded = JSON.parse(m[1]);
  assert.equal(embedded.profiles.length, demoData.profiles.length);
  for (let i = 0; i < demoData.profiles.length; i += 1) {
    assert.equal(embedded.profiles[i].id, demoData.profiles[i].id);
    assert.equal(embedded.profiles[i].sampleCount, demoData.profiles[i].sampleCount);
    assert.equal(embedded.profiles[i].firstPcmP50, demoData.profiles[i].firstPcmP50);
    assert.equal(embedded.profiles[i].firstPcmP95, demoData.profiles[i].firstPcmP95);
    assert.equal(embedded.profiles[i].firstPcmMax, demoData.profiles[i].firstPcmMax);
    assert.equal(embedded.profiles[i].vramWarmDeltaMiB, demoData.profiles[i].vramWarmDeltaMiB);
    assert.deepEqual(embedded.profiles[i].samplesFirstPcm, demoData.profiles[i].samplesFirstPcm);
  }
  assert.ok(Array.isArray(embedded.igpuProfiles), 'EMBEDDED_DATA.igpuProfiles present');
  assert.equal(embedded.igpuProfiles.length, demoData.igpuProfiles.length);
  for (let i = 0; i < demoData.igpuProfiles.length; i += 1) {
    assert.equal(embedded.igpuProfiles[i].id, demoData.igpuProfiles[i].id);
    assert.equal(embedded.igpuProfiles[i].sampleCount, demoData.igpuProfiles[i].sampleCount);
    assert.equal(embedded.igpuProfiles[i].firstPcmP50, demoData.igpuProfiles[i].firstPcmP50);
    assert.equal(embedded.igpuProfiles[i].firstPcmP95, demoData.igpuProfiles[i].firstPcmP95);
    assert.equal(embedded.igpuProfiles[i].totalP50, demoData.igpuProfiles[i].totalP50);
    assert.equal(embedded.igpuProfiles[i].rssWarmMiB, demoData.igpuProfiles[i].rssWarmMiB);
    assert.equal(embedded.igpuProfiles[i].zeroTorch, demoData.igpuProfiles[i].zeroTorch);
    assert.deepEqual(embedded.igpuProfiles[i].samplesFirstPcm, demoData.igpuProfiles[i].samplesFirstPcm);
  }

  assert.ok(Array.isArray(embedded.cpuProfiles), 'EMBEDDED_DATA.cpuProfiles present');
  assert.equal(embedded.cpuProfiles.length, demoData.cpuProfiles.length);
  for (let i = 0; i < demoData.cpuProfiles.length; i += 1) {
    assert.equal(embedded.cpuProfiles[i].id, demoData.cpuProfiles[i].id);
    assert.equal(embedded.cpuProfiles[i].sampleCount, demoData.cpuProfiles[i].sampleCount);
    assert.equal(embedded.cpuProfiles[i].firstPcmMs, demoData.cpuProfiles[i].firstPcmMs);
    assert.equal(embedded.cpuProfiles[i].firstPcmP50, demoData.cpuProfiles[i].firstPcmP50);
    assert.deepEqual(embedded.cpuProfiles[i].samplesFirstPcm, demoData.cpuProfiles[i].samplesFirstPcm);
  }

  const release030 = readFileSync('docs/releases/0.3.0.md', 'utf8');
  assert.doesNotMatch(release030, /\]\(\.\.\//, 'docs/releases/0.3.0.md must use full GitHub blob URLs so links work on GitHub Release pages');

  // Verify extracted <script> parses cleanly with zero syntax errors
  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, '<script> block present in demo/index.html');
  assert.doesNotThrow(() => new Function(scriptMatch[1]), 'demo/index.html <script> must parse cleanly');

  assert.ok(html.includes('data-env="igpu"'), 'Top-level iGPU tab present');
  assert.ok(html.includes('value="igpu_native_bf16"'), 'Live Lab includes igpu_native_bf16 option');
  assert.ok(html.includes('value="igpu_native_f32"'), 'Live Lab includes igpu_native_f32 option');
  assert.ok(html.includes('value="plain_cuda"'), 'Live Lab uses plain_cuda mode');
  assert.ok(!html.includes('value="official_cuda"'), 'Live Lab no longer labels local non-TRT mode as official_cuda');
  assert.ok(!html.includes('已完成约'), 'Race simulation does not invent intermediate completion percentage');
});
