import assert from 'node:assert/strict';
import { link, mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { VoiceLibrary } from '../dist/voices.js';

const raw = {
  schemaVersion: 1, backend: 'python', device: 'igpu', acceleration: 'ggml-ov-native',
  python: 'python.exe', stateDir: '.', threads: 4, timeoutMs: 1000,
  ggmlGptDirectory: 'gpt', ovSovitsDirectory: 'sovits', ovFrontendDirectory: 'frontend',
  referenceNativePath: 'default.npz',
};

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'sovitskit-voices-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const source = join(dir, 'config.json');
  await writeFile(source, JSON.stringify(raw));
  return { dir, source, library: new VoiceLibrary(join(dir, 'voices')) };
}

test('voice imports keep paths relative to the source and discover manually added roles on rescan', async t => {
  const { dir, source, library } = await fixture(t);
  assert.deepEqual(await library.list(), []);
  const prepare = join(dir, 'prepare.json');
  await writeFile(prepare, '{}');
  await library.add('小雨', source, prepare);
  const folder = join(library.root, '小雨');
  assert.deepEqual(await readdir(folder), ['voice.json']);
  await assert.rejects(library.add('小雨', source), { code: 'EEXIST' });
  const manual = join(library.root, 'Alice');
  await mkdir(manual);
  await writeFile(join(manual, 'voice.json'), JSON.stringify({ ...raw, prepareConfig: 'prepare.json' }));
  const voices = await library.all();
  assert.deepEqual([...voices.keys()], ['Alice', '小雨']);
  assert.equal(voices.get('Alice').prepareConfig, join(manual, 'prepare.json'));
  assert.equal(voices.get('Alice').referenceNativePath, join(manual, 'default.npz'));
  assert.equal(voices.get('小雨').prepareConfig, prepare);
  assert.equal(voices.get('小雨').ggmlGptDirectory, join(dir, 'gpt'));
  await writeFile(join(folder, 'mine.wav'), 'keep');
  await library.remove('小雨');
  assert.deepEqual(await library.list(), ['Alice']);
  assert.equal(await readFile(join(folder, 'mine.wav'), 'utf8'), 'keep');
  await library.add('小雨', source);
  assert.equal((await library.get('小雨')).prepareConfig, undefined);
});

test('emotion bindings check SoVITS identity and preserve the default and original files', async t => {
  const { dir, source, library } = await fixture(t);
  await library.add('小雨', source);
  const folder = join(dir, 'happy');
  const npz = join(dir, 'calm.npz');
  await mkdir(folder);
  await mkdir(join(dir, 'sovits'));
  await writeFile(npz, 'keep');
  await writeFile(join(dir, 'sovits/manifest.json'), JSON.stringify({ identity: { weights: 'model-a' } }));
  await writeFile(join(folder, 'manifest.json'), JSON.stringify({ identity: { sovitsSha256: 'model-b' } }));
  await assert.rejects(library.setEmotion('小雨', '开心', folder), /reference_native.npz/);
  await writeFile(join(folder, 'reference_native.npz'), '');
  await assert.rejects(library.setEmotion('小雨', '开心', folder), /different SoVITS/);
  await writeFile(join(folder, 'manifest.json'), JSON.stringify({ identity: { sovitsSha256: 'model-a' } }));
  await library.setEmotion('小雨', '开心', folder);
  await library.setEmotion('小雨', '平静', npz);
  await assert.rejects(library.setEmotion('小雨', '开心', npz), /already exists/);
  await assert.rejects(library.setEmotion('小雨', 'a/b', npz), /label/);
  assert.deepEqual((await library.get('小雨')).emotionReferences, { 开心: folder, 平静: npz });
  await library.removeEmotion('小雨', '平静');
  const config = await library.get('小雨');
  assert.deepEqual(config.emotionReferences, { 开心: folder });
  assert.equal(config.referenceNativePath, resolve(dir, 'default.npz'));
  assert.equal(await readFile(npz, 'utf8'), 'keep');
  assert.deepEqual(JSON.parse(await readFile(source, 'utf8')), raw);
});

test('reserved names, traversal, junctions and linked indexes cannot redirect library edits', async t => {
  const { dir, source, library } = await fixture(t);
  for (const name of ['', '..', '../bad', 'a\\b', 'a:b', 'CON.txt', 'x.', 'x ', 'default', 'Default']) {
    await assert.rejects(library.add(name, source), /Invalid voice name/);
  }
  await mkdir(library.root);
  const outside = join(dir, 'outside');
  await mkdir(outside);
  await symlink(outside, join(library.root, 'alias'), 'junction');
  await assert.rejects(library.add('alias', source), /link/);
  await writeFile(join(outside, 'voice.json'), 'keep');
  await mkdir(join(library.root, 'linked'));
  await link(join(outside, 'voice.json'), join(library.root, 'linked/voice.json'));
  assert.deepEqual(await library.list(), []);
  await assert.rejects(library.remove('alias'), /link/);
  await assert.rejects(library.remove('linked'), /unsafe/);
  assert.equal(await readFile(join(outside, 'voice.json'), 'utf8'), 'keep');
});
