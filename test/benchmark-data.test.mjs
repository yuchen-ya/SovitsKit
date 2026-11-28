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
  const evidenceText = readFileSync('docs/benchmark-evidence-0.2.0.json', 'utf8');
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
});

test('demo/index.html EMBEDDED_DATA stays synced with demo/data.json and avoids overclaimed labels', () => {
  const html = readFileSync('demo/index.html', 'utf8');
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
  assert.ok(html.includes('value="plain_cuda"'), 'Live Lab uses plain_cuda mode');
  assert.ok(!html.includes('value="official_cuda"'), 'Live Lab no longer labels local non-TRT mode as official_cuda');
  assert.ok(!html.includes('已完成约'), 'Race simulation does not invent intermediate completion percentage');
});
