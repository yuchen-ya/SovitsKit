import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
test('npm dry-run allowlist excludes private assets, internal reports and machine paths',()=>{
  const npm=process.env.npm_execpath ?? resolve(dirname(process.execPath),'node_modules/npm/bin/npm-cli.js');
  const pack=JSON.parse(execFileSync(process.execPath,[npm,'pack','--dry-run','--json','--ignore-scripts','--cache',resolve('.sovitskit/cache/npm-audit')],{encoding:'utf8',windowsHide:true}))[0];
  const paths=pack.files.map(f=>f.path);
  for(const p of ['docs/releases/0.3.0.md','docs/releases/0.3.1.md','docs/releases/0.4.0.md','docs/releases/0.5.0.md','dist/wasapi.js','dist/playback.js','python/quantize_ggml_gpt.py','python/optimize_ov_sovits.py','dist/voice-cli.js','dist/voice-pool.js','dist/voices.js','dist/voice-export.js','dist/request.js','python/export_voice_reference.py','patches/gpt-sovits-e91506f1.patch','scripts/apply-upstream-patch.py','scripts/service-windows.ps1','native/ggml_gpt/build.ps1','native/ggml_gpt/sovitskit_ggml_gpt.cpp','native/ggml_gpt/sovitskit_ggml_gpt.h','native/ggml_gpt/third_party/ggml/ggml.h','native/ggml_gpt/third_party/ggml/LICENSE','portable/kit.mjs','portable/start.cmd','portable/stop.cmd','dist/cli.js','dist/index.js','dist/supervisor.js','python/worker.py','python/worker_igpu_native.py','python/ggml_gpt.py','python/ov_sovits.py','python/ov_frontend.py','python/trt_speaker.py','python/prepare_trt_speaker.py','LICENSE','licenses/GPT-SoVITS-cpp-Apache-2.0.txt']) assert.ok(paths.includes(p),p);
  for(const p of paths) {
    assert.match(p,/^(?:dist\/[^/]+\.(?:js|d\.ts)|python\/[^/]+\.py|patches\/gpt-sovits-e91506f1\.patch|portable\/[^/]+\.(?:mjs|cmd)|licenses\/[^/]+\.txt|requirements\/(?:[^/]+\.txt|README\.md|(?:cpu|gpu)-inputs\.sources\.json)|scripts\/(?:prepare-runtime\.ps1|apply-upstream-patch\.py|service-windows\.ps1|(?:stage|verify)-runtime\.mjs|fetch-inputs\.mjs)|native\/ggml_gpt\/(?:build\.ps1|sovitskit_ggml_gpt\.(?:cpp|h)|third_party\/ggml\/(?:[^/]+\.h|LICENSE))|docs\/(?:benchmark|interfaces|engine-compatibility|portable-runtime|reference-features|developer-setup|models|releases\/0\.(?:[12345]\.0|3\.1))\.md|README\.md|LICENSE|THIRD_PARTY_NOTICES\.md|package\.json)$/);
    const content=readFileSync(p,'utf8');
    assert.doesNotMatch(content,/\b[A-Z]:[\\/]|\\Users\\|miniconda3/i,p);
  }
});
