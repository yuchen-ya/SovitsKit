import { lstat, mkdir, open, readdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { loadConfig, validateConfig, type Config } from './config.js';

type VoiceConfig = Config & { prepareConfig?: string };

export function validVoiceName(name: string): boolean {
  return typeof name === 'string' && !!name && name === name.trim() && !name.endsWith('.')
    && name.toLowerCase() !== 'default'
    && !/[<>:"/\\|?*\x00-\x1f]/.test(name)
    && !/^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]) *(?:\.|$)/i.test(name);
}

async function inspect(path: string) {
  return lstat(path).catch(error => {
    if (error.code !== 'ENOENT') throw error;
    return undefined;
  });
}

async function checkDirectory(path: string) {
  const info = await inspect(path);
  if (info && !info.isDirectory()) throw new Error('Expected a directory, not a file or link: ' + path);
  return !!info;
}

async function loadVoice(path: string): Promise<VoiceConfig> {
  const config: VoiceConfig = await loadConfig(path);
  if (config.prepareConfig !== undefined) {
    if (typeof config.prepareConfig !== 'string' || !config.prepareConfig.trim()) throw new Error('Invalid prepareConfig path');
    config.prepareConfig = resolve(dirname(path), config.prepareConfig);
  }
  return config;
}

async function checkReference(path: string, config: Config) {
  if (config.acceleration !== 'ggml-ov-native') throw new Error('Emotions require acceleration=ggml-ov-native');
  const info = await lstat(path);
  const manifest = join(info.isDirectory() ? path : dirname(path), 'manifest.json');
  if (info.isDirectory()) {
    if (!(await inspect(join(path, 'reference_native.npz')))?.isFile()) throw new Error('Missing reference_native.npz');
  } else if (!info.isFile() || !/\.npz$/i.test(path)) {
    throw new Error('Expected a native .npz file or reference directory');
  }
  const metadata = await inspect(manifest);
  if (!metadata && info.isFile()) return;
  if (!metadata?.isFile()) throw new Error('Missing or unsafe reference manifest.json');
  const sovits = JSON.parse(await readFile(manifest, 'utf8')).identity?.sovitsSha256;
  const engine = join(config.ovSovitsDirectory!, 'manifest.json');
  if (sovits && (await inspect(engine))?.isFile()) {
    const weights = JSON.parse(await readFile(engine, 'utf8')).identity?.weights;
    if (weights && weights !== sovits) throw new Error('Reference belongs to different SoVITS weights');
  }
}

/** Each voice is a normal config. We only own its voice.json, never the referenced assets. */
export class VoiceLibrary {
  readonly root: string;

  constructor(root: string) {
    this.root = resolve(root);
  }

  async list(): Promise<string[]> {
    if (!await checkDirectory(this.root)) return [];
    const names: string[] = [];
    for (const entry of await readdir(this.root, { withFileTypes: true })) {
      if (!entry.isDirectory() || !validVoiceName(entry.name)) continue;
      const info = await inspect(join(this.root, entry.name, 'voice.json'));
      if (info?.isFile() && info.nlink === 1) names.push(entry.name);
    }
    return names.sort();
  }

  private async entry(name: string): Promise<string> {
    if (!validVoiceName(name)) throw new Error('Invalid voice name');
    if (!await checkDirectory(this.root) || !(await readdir(this.root)).includes(name)) {
      throw new Error('Unknown voice: ' + name);
    }
    const dir = join(this.root, name);
    await checkDirectory(dir);
    const path = join(dir, 'voice.json');
    const info = await inspect(path);
    if (!info?.isFile() || info.nlink !== 1) throw new Error('Missing or unsafe voice.json for ' + name);
    return path;
  }

  async get(name: string): Promise<VoiceConfig> {
    return loadVoice(await this.entry(name));
  }

  async all(): Promise<Map<string, Config>> {
    const voices = new Map<string, Config>();
    for (const name of await this.list()) voices.set(name, await loadVoice(join(this.root, name, 'voice.json')));
    return voices;
  }

  async add(name: string, configPath: string, prepareConfig?: string): Promise<void> {
    if (!validVoiceName(name)) throw new Error('Invalid voice name');
    const config = await loadVoice(configPath);
    if (prepareConfig !== undefined) {
      if (!(await lstat(prepareConfig)).isFile()) throw new Error('Expected a prepareConfig file');
      config.prepareConfig = resolve(prepareConfig);
    }
    if (!await checkDirectory(this.root)) await mkdir(this.root, { recursive: true });
    const dir = join(this.root, name);
    if (!await checkDirectory(dir)) await mkdir(dir);
    await writeFile(join(dir, 'voice.json'), JSON.stringify(config, null, 2) + '\n', { flag: 'wx' });
  }

  async remove(name: string): Promise<void> {
    await unlink(await this.entry(name));
  }

  async setEmotion(name: string, label: string, path: string): Promise<void> {
    await this.editEmotion(name, label, resolve(path));
  }

  async removeEmotion(name: string, label: string): Promise<void> {
    await this.editEmotion(name, label);
  }

  private async editEmotion(name: string, label: string, reference?: string) {
    const path = await this.entry(name);
    // Reserve the temporary file before reading so concurrent edits cannot lose a binding.
    const pending = path + '.tmp';
    const file = await open(pending, 'wx');
    let published = false;
    try {
      const config = await loadVoice(path);
      const refs = config.emotionReferences ?? {};
      if (reference !== undefined) {
        if (Object.hasOwn(refs, label)) throw new Error('Emotion already exists: ' + label);
        await checkReference(reference, config);
        config.emotionReferences = { ...refs, [label]: reference };
      } else {
        if (!Object.hasOwn(refs, label)) throw new Error('Unknown emotion: ' + label);
        delete refs[label];
        if (!Object.keys(refs).length) delete config.emotionReferences;
      }
      validateConfig(config);
      await file.writeFile(JSON.stringify(config, null, 2) + '\n');
      await rename(pending, path);
      published = true;
    } finally {
      await file.close();
      if (!published) await unlink(pending);
    }
  }
}
