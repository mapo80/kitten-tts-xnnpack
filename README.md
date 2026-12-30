# KittenTTS Nano on XNNPACK

Italian speech synthesis that runs offline in the browser and in Node.js, at 24 kHz, with four voices: **Francesca**, **Alessandro**, **Giorgio** and **Davide**. One TFLite file, one small WebAssembly module, no server.

**Version 0.2.0 fixes the audio and improves everything else.** Version 0.1.0 was hoarse, noisy and out of tune. The new version measures almost the same as the original ONNX model. Compared with v0.1.0 it is also faster, uses about 60% less memory and downloads 29% less.

| | Original ONNX | v0.1.0 | **v0.2.0** |
| --- | ---: | ---: | ---: |
| Similarity to ONNX (PESQ, 4.64 means identical) | 4.64 | 1.37 | **4.56** |
| Pitch error, typical | – | 67 cents | **0.9 cents** |
| Voiced speech more than a semitone off | – | 34% | **0.6%** |
| Whistle at 9.6 kHz, above its surroundings | 2.1 dB | 22.4 dB | **2.1 dB** |
| Noise at 6–11.5 kHz in voiced speech | -42.9 dB | -32.0 dB | **-42.9 dB** |
| Clips with the exact ONNX timing | – | 3 of 56 | **56 of 56** |
| Model file | 17.36 MB | 17.19 MB | **12.02 MB** |
| WebAssembly runtime | 14,849 KB | 110 KB | **71 KB** |
| WebAssembly memory, 8-second sentence | not measured | 105 MB | **41 MB** |
| Browser package, all files | 34.27 MB | 17.51 MB | **12.47 MB** |
| Compute time per second of speech, Galaxy Tab S8 | 0.78 s | 0.53 s | **0.30 s** |

The audio rows are means over 56 clips: 14 sentences in four voices. See how [audio](#audio-quality) and [speed](#speed) were measured.

![Spectrograms of one sentence in the four voices, for ONNX, v0.1.0 and v0.2.0](docs/spectrograms.png)

*One sentence in the four voices. In the middle column, the haze over the speech is the noise of v0.1.0 and the horizontal line at 9.6 kHz is its whistle. Both are gone on the right.*

**Listen to before and after:** [four voices in one WAV](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/four-voices.wav) or the [offline player](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/listen.html) with 12 clips per version. Each voice plays ONNX first, then v0.1.0, then v0.2.0. Single voices: [Francesca](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/francesca.wav), [Alessandro](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/alessandro.wav), [Giorgio](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/giorgio.wav), [Davide](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.2.0/davide.wav).

## Generate a WAV

Use Node.js 22 or later. Download `kitten-runtime.zip`, `kitten-it.zip` and `SHA256SUMS` from the same [release](https://github.com/mapo80/kitten-tts-xnnpack/releases/latest) into an empty directory, then:

```sh
grep '  kitten-' SHA256SUMS | shasum -a 256 -c -
unzip kitten-runtime.zip
unzip kitten-it.zip
node bin/kitten.mjs --voice francesca --text "Buongiorno, come stai?" --output hello.wav
```

There are no npm dependencies. The command writes mono PCM16, refuses to overwrite a file and prints its timings. Voice names are lowercase and the default is `francesca`. `--model-dir` changes the default `models/` directory.

The CLI normalizes Italian numbers, dates and currency, converts text to phonemes and splits long inputs at spaces when possible. A segment holds at most 150 phonetic symbols. Segments are synthesized separately, each with its own gain and fades. The speaking speed is fixed at 1.06.

## What was wrong in v0.1.0

The upstream weights were already 8-bit integers, so 8-bit weights were not the problem. v0.1.0 also forced the activations, the vocoder and the waveform into 8 bits, and it contained three plain bugs.

To locate the damage, one stage at a time ran in the released INT8 engine while everything else stayed in ONNX, with the same durations and the same noise. The last four rows reproduce a single defect inside ONNX.

| Isolated part | PESQ | What it did to the voice |
| --- | ---: | --- |
| Encoder with 8-bit activations | 1.93 | Degraded text and prosody features |
| Generator with 8-bit activations | 2.12 | Hoarseness, harmonics-to-noise ratio down 2.8 dB |
| Spectral output, inverse STFT and waveform in 8 bits | 2.30 | Broadband noise |
| **Bug:** log magnitude capped at 2, real values reach 3.3 | 3.85 | Loud vowels and attacks flattened |
| **Bug:** scale taken from graph node 1980 instead of 1981 | 4.15 | Pitch and energy features clipped at 1.9 instead of 14.2 |
| **Bug:** two noise convolutions saturated | 4.32 | Lost detail |
| Inverse STFT basis rounded to 8 bits | 4.42 | Constant whistle at 9.6 kHz |

Each value is the mean of the four voices on one sentence. The data is in [diagnosis.json](benchmark/diagnosis.json).

## How v0.2.0 fixes it

- **Float activations, integer weights.** Everything computed while speaking is float32. The stored weights stay integers of at most 8 bits, also in memory.
- **An exact vocoder.** Excitation phase, STFT, Snake activations, inverse STFT and waveform are computed in float. The fixed-point kernels, lookup tables, gain equalization and activation calibration of v0.1.0 were deleted.
- **A smaller file.** Layers that do not affect pitch and timing use coarser integer steps, with the rounding chosen to cancel errors at the output of each filter. All integers are then packed with lossless entropy coding (rANS) and unpacked once while loading, in about 27 ms on an M2 Pro.
- **16-bit voice profiles.** The 8-bit profiles alone changed the timing of 7 clips out of 48 and lowered PESQ to 3.91. The new ones measure 4.64 and take 80 KB per voice.

### Why it is faster and lighter

- **Half the multiplications in the vocoder.** Convolutions use Toom-Cook transforms, the one-dimensional relative of Winograd convolution. The result is the same up to float rounding, about 128 dB down.
- **XNNPACK where the time goes.** All 221 convolutions and linear layers multiply matrices with XNNPACK GEMM microkernels, generated by its own tool in a [shape chosen for this model](runtime/kitten/xnnpack/README.md). A small dedicated executor replaces XNNPACK's operator layer, which would keep every weight in memory as float32.
- **Two builds, one download.** Browsers with relaxed SIMD load a variant with fused multiply-add. The others load the plain SIMD build. [engine.mjs](lib/engine.mjs) chooses.
- **Weights expanded only when needed.** Each small panel of 8-bit weights becomes float just before it is multiplied.
- **Planned memory.** Activations share one arena, the weights are unpacked over the model file itself, and the heap grows only by what is needed.

### Where the bits go

Pitch and timing are fragile: small errors in the language encoder add up through twelve passes. That part keeps the upstream integers exactly. The text encoder, the energy branch, the decoder and the generator tolerate much coarser steps.

| Storage tried | Model file | PESQ, mean / worst | Pitch error | Clips with changed timing |
| --- | ---: | ---: | ---: | ---: |
| Upstream integers, lossless packing | 15.31 MB | 4.64 / 4.60 | 0.1 cents | 0 of 56 |
| **Released: exact prosody, coarser elsewhere** | **12.02 MB** | **4.56 / 4.33** | **0.9 cents** | **0 of 56** |
| 4 bits outside the language encoder | 12.29 MB | 3.84 / 3.12 | 5.4 cents | 14 of 56 |
| Coarser prosody too | 10.75 MB | 3.93 / 3.10 | 4.5 cents | 11 of 56 |

Four bits everywhere was worse: the language encoder alone then shifts the pitch by about 40 cents. The last two rows are probably milder than their PESQ suggests, because PESQ reacts strongly to the phase drift caused by a few cents of pitch difference.

## Audio quality

| Mean of 56 clips | ONNX | ONNX, other random noise | v0.1.0 | **v0.2.0** |
| --- | ---: | ---: | ---: | ---: |
| PESQ, 4.64 is identical | 4.64 | 4.59 | 1.37 | **4.56** |
| STOI, 1 is identical | 1.000 | 1.000 | 0.864 | **0.999** |
| Harmonics-to-noise ratio, dB | 11.1 | 11.1 | 7.9 | **11.0** |
| Noise at 6–11.5 kHz in voiced speech, dB | -42.9 | -42.9 | -32.0 | **-42.9** |
| Tone at 4.8 kHz above neighbours, dB | 0.4 | 0.5 | 8.4 | **0.4** |
| Tone at 9.6 kHz above neighbours, dB | 2.1 | 2.0 | 22.4 | **2.1** |
| Median pitch error per clip, cents | 0.0 | 0.6 | 67.3 | **0.9** |
| Voiced frames off by over 100 cents, % | 0.0 | 0.4 | 33.7 | **0.6** |
| Word start difference, ms | 0.0 | 0.0 | 42.5 | **0.0** |
| Utterance length difference, ms | 0.0 | 0.0 | 67.4 | **0.0** |
| Worst clip, PESQ | 4.64 | 4.53 | 1.22 | **4.33** |

The model excites unvoiced sounds with random noise, so ONNX never produces the same samples twice. The second column compares ONNX with itself under another noise sequence. It is the realistic ceiling, and v0.2.0 is close to it.

- **Sentences.** Four were held out from the start and ten were added for this test. Every clip is in [quality.json](benchmark/quality.json).
- **Reference.** The upstream ONNX file in ONNX Runtime with graph optimizations off. The default level replaces three matrix products with approximations and shifts the pitch slightly.
- **PESQ, STOI and pitch** use the token durations of the system under test in the reference, so that frames line up. Timing and noise measurements use free-running output.
- **Intelligibility.** Whisper transcribes all versions almost perfectly, including the damaged one, so it says nothing about quality here.

These are measurements, not a formal listening test. Use the player to judge by ear.

## Speed

The browser package ran in a fresh worker with one inference thread while a 3D avatar rendered. The order was ONNX, v0.1.0, v0.2.0, then the reverse. After one warm-up, each pass synthesized the same 16 sentence and voice pairs. ONNX is the earlier browser deployment on ONNX Runtime Web. Chrome used the relaxed SIMD build.

**Galaxy Tab S8, Chrome 159:** 45% less time than v0.1.0 and 62% less time than ONNX.

| | ONNX | v0.1.0 | **v0.2.0** |
| --- | ---: | ---: | ---: |
| Compute time per second of speech, s | 0.777 | 0.534 | **0.296** |
| Mean time per sentence, ms | 2,394 | 1,630 | **912** |
| 95th percentile, ms | 3,490 | 2,346 | **1,324** |
| Engine start, ms | 2,755 | 859 | **799** |
| Start plus first sentence, ms | 5,154 | 2,403 | **1,684** |
| Avatar frames per second meanwhile | 60 | 60 | **60** |

On the tablet, the plain SIMD build for browsers without relaxed SIMD took 33% less time than v0.1.0 in a separate run. Android limited the fast cores to about 1.4 of 3.0 GHz during these runs. That affects all engines alike, so compare the columns and not these times with the ones published for v0.1.0.

Chrome on an Apple M2 Pro showed a similar gain, but that computer was too busy for figures worth publishing. All requests are in [tablet.json](benchmark/tablet.json).

## Memory

WebAssembly heap in a fresh Node.js process, after loading and after each sentence. The heap never shrinks, so these are peaks.

| MB | v0.1.0 | **v0.2.0** |
| --- | ---: | ---: |
| After loading | 51 | **18** |
| 1-second sentence | 61 | **22** |
| 4-second sentence | 73 | **32** |
| 8-second sentence | 105 | **41** |

## Download size

| MB | ONNX | v0.1.0 | **v0.2.0** | v0.2.0, gzip |
| --- | ---: | ---: | ---: | ---: |
| WebAssembly | 14.85 | 0.11 | **0.07** | 0.03 |
| Model | 17.21 | 17.19 | **12.02** | 11.95 |
| Four voice profiles | 2.09 | 0.16 | **0.32** | 0.27 |
| JavaScript and vocabulary | 0.12 | 0.05 | **0.05** | 0.02 |
| **Total** | 34.27 | 17.51 | **12.47** | 12.27 |

The complete package is 29% smaller than v0.1.0 and 64% smaller than the ONNX deployment. With gzip it is 12.27 MB against 15.78 MB and 21.07 MB.

Entropy-coded weights no longer shrink under gzip, so the gain is smaller over a compressed connection. The WebAssembly row counts one build, because a browser downloads only one.

<details>
<summary>What the model file contains</summary>

| Bytes | v0.1.0 | v0.2.0 |
| --- | ---: | ---: |
| Weights | 16,152,254 | 11,517,954 |
| Entropy tables | – | 8,000 |
| Graph, with weight scales | 561,675 | 238,386 |
| Convolution biases | 204,440 | 157,336 |
| Lookup tables and other constants | 274,207 | 103,076 |
| **Total** | **17,192,576** | **12,024,752** |

</details>

## What runs where

| Component | Purpose |
| --- | --- |
| [conversion](conversion/) | Weight compression, graph conversion, entropy coding, verification and voice profiles for one pinned Italian checkpoint |
| [runtime/kitten](runtime/kitten/) | WebAssembly executor, Toom-Cook convolutions, XNNPACK microkernels, speech operators, memory planner, weight decoder and native reference runner |
| [runtime/xnnrt](runtime/xnnrt/) | Standalone TFLite reader, partitioner, kernels and XNNPACK delegate logic extracted from the DocCornerNet deployment toolchain |
| [docker](docker/) | Pinned XNNPACK build for the general runner, with size patches, operator trimming and a single-thread pthreadpool shim |
| [lib](lib/) and [bin](bin/) | Text processing, trusted asset checks, WAV output and CLI |
| [benchmark](benchmark/) | Per-clip and per-request measurements behind every figure on this page |

The encoder turns token IDs and a prosody vector into durations and two feature streams. The host repeats them to frame resolution. The decoder produces 600 float samples per frame. The host trims silence, fades and normalizes.

**Use the supplied runtime for this model.** The graph has two dynamic subgraphs and custom operators, including the weight decoder, so stock TFLite cannot run the file. The [native runner](runtime/kitten/runner.cpp) expands the weights first, after which TensorFlow Lite 2.20 delegates all 221 convolutions to XNNPACK.

The general xnnrt runner is separate and handles a subset of ordinary single-subgraph models. It is not used for speech:

```sh
node dist/xnnrt-run.cjs model.tflite input.bin output.bin
```

Supply one raw little-endian file per input and one destination per output, in tensor order. Output files are replaced. Only use trusted models.

## Convert from source

Tested on macOS arm64 with Python 3.11.14. Run at the root of a source checkout.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
hf download KittenML/kitten-tts-2-nano \
  kitten_tts_2_nano_it.onnx voices_it.npz vocab.json \
  --revision 0843ae614780b04e4260c91b601e374c4b81250d \
  --local-dir build/upstream
unzip kitten-it-weights.zip   # from the release: the exact integers of v0.2.0
sh tools/convert.sh build/upstream build/weights
```

`convert.sh` builds the TFLite file, decodes it again to prove that every integer survived, writes the voice profiles and compares the hashes with [approved.json](lib/approved.json). Without the second argument it packs the upstream integers without loss into a 15.31 MB file. The hash check then stops with a message, because that is not the released build. To use it, copy `models/sha256.json` to `lib/approved.json`.

To recompute the compressed integers instead of downloading them:

```sh
python conversion/compress.py build/upstream conversion/steps.json build/weights
```

This takes two to three minutes. Parallel floating-point sums are not bit-reproducible: a second run changed 97 integers out of 6.5 million by one unit. The result is equivalent, but its hash differs from the release.

The compressed style projections only cover the four released voices. **Adding a voice requires a new compression run that includes it.**

## Build the runtime

With Emscripten 7.0.4 active, this builds both speech modules. They need no library:

```sh
sh tools/build.sh
```

The separate general runner needs the XNNPACK SDK. Extract the optional `xnnpack-sdk.zip` from the release into the checkout first, or rebuild it from upstream sources:

```sh
docker buildx build --target export-xnnpack-libs \
  --output type=local,dest=build .
sh tools/build.sh
```

XNNPACK is pinned to `585e73e63cb35c8a416c83a48ca9ab79f7f7d45e`. A local rebuild without Docker gave byte-identical XNNPACK libraries. The Docker recipe itself was not rerun. Everything runs on a single thread.

## Reproduce the checks

```sh
npm test                                   # text, four voices, damaged files
python tests/size.py models/kitten-it.tflite
python tests/xnnrt.py
python tests/benchmark.py                  # recomputes the published figures
python conversion/reference.py build/upstream build/reference build/weights
node tests/parity.mjs                      # waveforms against ONNX, --simd for the plain build
sh tests/probe.sh && node tests/tensors.mjs   # 409 intermediate tensors
node build/conv.cjs                        # convolutions against a double-precision loop
build/model models/kitten-it.tflite        # damaged and truncated model files
node tools/benchmark.mjs                   # local timing and WAV hashes
```

With the same weights, the runtime reproduces ONNX with identical durations on all 48 sentence and voice pairs, and 30–72 dB of waveform signal-to-noise ratio on the 16 pairs that are synthesized in full. The lowest value comes from a single 25 ms frame. The [parity log](benchmark/parity.txt) and the [native TFLite plan](benchmark/native.txt) are recorded.

`python tools/release.py` writes the release archives and checksums to `release/`. Generated assets and upstream weights stay outside version control.

## Limits

- One checkpoint, one language, four voices, one speaking speed.
- Speed was measured on one tablet. Safari, Firefox, x86 computers and phones are untested.
- The two WebAssembly builds differ in the last bits of the waveform.
- PESQ and pitch differences are small but not zero. The lossless 15.31 MB build is the choice when every last detail matters.

## Licensing

See [LICENSE](LICENSE), [NOTICE](NOTICE), [xnnrt attribution](runtime/xnnrt/NOTICE) and [dependency licenses](licenses/). The Italian model and synthetic voice profiles are derived from KittenML KittenTTS 2 Nano under Apache-2.0. This conversion is independent of KittenML.
