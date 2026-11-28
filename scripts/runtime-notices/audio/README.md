# Audio libraries in SovitsKit 0.1.0

The Python wheels retain their own licenses in `python/Lib/site-packages`.
This directory supplements them with native-library and CUDA decoder notices.
These libraries retain their separate license terms, including the right to
modify and replace the LGPL libraries. Their license texts must accompany the
binary distribution. No external license agreement has been accepted by this
audit.

## Release mapping

| Component | License and corresponding source |
| --- | --- |
| SoundFile 0.13.1 | BSD-3-Clause; `soundfile-0.13.1.tar.gz` |
| SovitsKit core build of libsndfile 1.2.2 | LGPL-2.1-or-later; `libsndfile-1.2.2-sovitskit-core-source.zip`, containing the unchanged official source archive and the build/verification scripts |
| Internal GSM 06.10, G72x, ALAC code in libsndfile | TU Berlin permissive, Sun permissive, Apache-2.0 respectively; notice files here and full source in the libsndfile archive |
| SovitsKit build of Python-SoXR 1.0.0 | LGPL-2.1-or-later; `soxr-1.0.0-sovitskit-source.zip`, with the unchanged SoXR source and exact nanobind/robin-map source used for the new extension |
| Python-SoXR's modified libsoxr 0.1.3-14-ga66f3ee and PFFFT | LGPL-2.1-or-later and PFFFT/FFTPACK permissive terms; the **actual fork**, C/C++ sources, CMake scripts and licenses are inside `soxr-1.0.0.tar.gz`, under `libsoxr/`, `src/`, and `cmake/` |
| nanobind 2.9.2 / its bundled robin-map binding support | BSD-3-Clause / MIT; full corresponding sources and exact notices are in `nanobind-2.9.2.tar.gz` inside the SoXR source companion. SoXR uses `NB_STATIC`; the new extension was compiled using this supplied source. The old upstream wheel's unrecorded binding-support revision is not claimed to be identified. |
| librosa 0.10.2 | ISC; `librosa-0.10.2.tar.gz` |
| audioread 3.1.0 | MIT; `audioread-3.1.0.tar.gz` |
| ffmpeg-python 0.2.0 | Apache-2.0; `ffmpeg-python-0.2.0.tar.gz`. This Python wrapper does not contain FFmpeg executables; the audited binary ZIPs contain no FFmpeg executable or libavcodec binary. |
| torchaudio 2.9.1+cpu / 2.9.1+cu128 | BSD-2-Clause; both runtime version files identify commit `a224ab24a7f4797f6707051257265e223e12576f`; matching source is `torchaudio-a224ab24a7f4797f6707051257265e223e12576f.tar.gz` |
| torchaudio CUDA cuCTC decoder | BSD-2-Clause, with CUTLASS-derived BSD-3-Clause and bitonic-topk Apache-2.0 code; supplemental notices here, source under `src/libtorchaudio/cuctc/` in that same torchaudio archive. The generic CUTLASS notice was retrieved from upstream v3.0.0; the decoder source identifies its derivation but does not pin a CUTLASS revision. |

Source bundles are assembled under `artifacts/0.1.0-dependency-sources/`.
Publish those companion files beside the binary release assets, including
`audio-source-index.json` and `SHA256SUMS-audio.txt`. Do not substitute a link to
the latest upstream branch for the versioned archives. This table covers the
audio stack; PyTorch, CUDA, NumPy and other general runtime dependencies have
their own notices and distribution requirements.

## Core libsndfile build and replacement

The original SoundFile wheel DLL contains statically linked FLAC, Vorbis, Opus,
LAME and mpg123. Its upstream Windows workflow runs an unpinned vcpkg installation.
The available binary repository identifies neither the full vcpkg source/patch
revision nor every codec version. Thus the original wheel DLL's complete
corresponding-source closure is **unresolved**. A generic libsndfile tarball is
not presented as its complete corresponding source. The preserved
`libsndfile-binaries-a3e6f976-build-recipes.zip` contains the real upstream recipe
and provenance metadata, without redistributing its other prebuilt binaries.

The replacement builds the same libsndfile 1.2.2 source with
`ENABLE_EXTERNAL_LIBS=OFF` and `ENABLE_MPEG=OFF`. No source files were modified.
This preserves WAV and the upstream built-in formats; it removes FLAC, Ogg,
Opus and MP3 support from SoundFile. The original SoundFile wheel metadata is
unchanged, but the release's libsndfile DLL is a separately built component.

From an x64 Visual Studio Developer PowerShell with CMake and Ninja:

```powershell
./build_libsndfile_core.ps1 -SourceArchive ./libsndfile-1.2.2.tar.xz -WorkDirectory ./core-build
```

Copy `core-build/libsndfile_x64.dll` to
`python/Lib/site-packages/_soundfile_data/libsndfile_x64.dll` in **both** runtime
profiles. Keep `_soundfile_data/COPYING` and the notice files. This loose DLL can
be replaced with a compatible modified build; SoXR can likewise be rebuilt and
its loose `soxr/soxr_ext.cp311-win_amd64.pyd` replaced. The source archives include
the upstream headers and scripts needed for those builds. No relinking of the
SovitsKit application is required for those replacements.

The audited local core build used MSVC 14.51.36231, Windows SDK 10.0.26100.0,
CMake 3.31.10 and Ninja, Release x64. DLL SHA-256:
`e8c8d1620d27dbbdf03251ea6df386a323383feb2b88384815353f8f62105527`.
`core-audio-validation.json` records 30 successful WAV round trips using the
release Python and SoundFile 0.13.1: five sample rates, mono/stereo and
PCM16/PCM24/FLOAT. The tests assert that the replacement DLL is actually loaded
and that FLAC/OGG/MP3 are absent. The separate packaging step must verify that
this DLL and these notices enter both final ZIPs. The original ZIP inventory is
in `original-audio-inventory.json`; it is not an assertion about rebuilt ZIPs.

## Rebuilt SoXR extension

`SOXR_BUILD.md` and `build_soxr.ps1` describe the same-ABI CPython 3.11 x64
extension rebuilt with exact nanobind 2.9.2 sources, including its complete
robin-map dependency. No SoXR/libsoxr sources were modified. New extension
SHA-256: `91da8ffc476dd5b8533bab3c06636e368ca7fb47b7bd235243ca668ce84e8a2e`.
All 195 upstream resample tests passed. Independent tone, DC, impulse and
streaming checks passed; 12 stereo rate/dtype outputs matched the old upstream
wheel exactly. See `soxr-rebuild-validation.json`. Final packaging must replace
`soxr/soxr_ext.cp311-win_amd64.pyd` and ship these corresponding sources/notices.

## Sources of the license material

- SoundFile and SoXR texts: extracted verbatim from the audited runtime wheels.
- libsndfile texts: official `libsndfile-1.2.2.tar.xz`, including the embedded
  GSM, G72x and ALAC notices.
- Apache-2.0 text: <https://www.apache.org/licenses/LICENSE-2.0.txt>.
- nanobind and robin-map: exact texts from the locally compiled
  `nanobind-2.9.2.tar.gz` source distribution.
- torchaudio/cuCTC: matching source commit above; CUTLASS notice:
  <https://github.com/NVIDIA/cutlass/blob/v3.0.0/LICENSE.txt>.

The PyPI source archives were checked against their release JSON SHA-256
digests. GitHub source downloads were retrieved from versioned upstream URLs;
their local SHA-256 values document the retrieved bytes. No signature
verification or bit-for-bit reproduction of the upstream wheels is claimed.
