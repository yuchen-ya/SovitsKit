# SoXR 1.0.0 release build

This source companion contains unchanged official PyPI source distributions
`soxr-1.0.0.tar.gz` and `nanobind-2.9.2.tar.gz`. The latter includes the complete
`ext/robin_map` source and its MIT license. SoXR's source includes its actual
modified libsoxr `0.1.3-14-ga66f3ee` and PFFFT. No source patches were applied.
The local build fixes nanobind 2.9.2 and statically compiles its supplied sources.

In an x64 Visual Studio Developer PowerShell, with CMake 3.31.10 and Ninja 1.13.1
on PATH, run:

```powershell
./build_soxr.ps1 -Python311 C:/path/to/python311/python.exe -WorkDirectory ./work
```

The script creates a private virtual environment, pins the Python build tools,
installs nanobind from the supplied source archive, and builds SoXR from the
supplied source archive. Build-tool downloads require network access. To use
non-PATH tools, pass `-CMake C:/path/to/cmake.exe -Ninja C:/path/to/ninja.exe`.
The resulting wheel is `work/wheel/soxr-1.0.0-cp311-cp311-win_amd64.whl`.
For an existing SoXR 1.0.0 runtime, replace only
`soxr/soxr_ext.cp311-win_amd64.pyd` with that wheel's file. Preserve the package's
other files and distribute these notices. The module is a loose replaceable
CPython 3.11 x64 extension; users may rebuild and replace it with a modified
compatible LGPL build. Relinking the application is unnecessary.

Release build: MSVC compiler 19.51.36256.0 (toolset directory 14.51.36231),
Windows SDK 10.0.26100.0, CMake 3.31.10, Ninja 1.13.1, Release x64.
PYD size: 362496 bytes. SHA-256:
`91da8ffc476dd5b8533bab3c06636e368ca7fb47b7bd235243ca668ce84e8a2e`.
Wheel SHA-256:
`e4129358539c965cd1e53f13479d7397c6ef9bb7ee57d5a67d868ccf6a208e36`.
These identify the actual tested outputs; rebuilds are not promised to be
bit-for-bit identical.

Validation used the release CPython 3.11 runtime: all 195 tests in upstream
`tests/test_resample.py` passed. `verify_soxr.py` additionally checks a 1 kHz
passband tone, rejection of a 12 kHz tone when converting 48 kHz to 16 kHz, DC
gain, impulse timing, streaming equivalence, and 12 rate/dtype/stereo cases.
The 12 result arrays were identical to a separate run of the original upstream
wheel in that validation. See `soxr-rebuild-validation.json` for measured values.
The finite stopband experiment measures that particular synthetic tone;
it is not a claim about all frequencies or all signals.

To validate an extracted wheel against an installed release Python with NumPy:

```powershell
python ./verify_soxr.py C:/path/to/extracted-wheel
```

The original upstream wheel's exact nanobind build revision was unrecorded;
this build establishes explicit corresponding binding sources for the new PYD.
`soxr-source-manifest.json` records the source URLs, release digests, linked
support version, and build-tool pins. LGPL-2.1-or-later governs SoXR/libsoxr;
PFFFT, nanobind, and robin-map retain the supplied separate notice texts.
