# KittenTTS Nano on XNNPACK

Generate Italian speech offline at 24 kHz with Node.js and WebAssembly SIMD. The four voices are **Francesca**, **Alessandro**, **Giorgio** and **Davide**. The model and voices ship as a separate release download.

On a Galaxy Tab S8, the complete browser speech package shrank from **34.27 MB to 17.51 MB**. Warm synthesis took **0.325 seconds per second of audio**. See the [device benchmark](#galaxy-tab-s8-benchmark) for individual timings, file sizes and quality limitations.

[Listen to the four voices side by side (WAV, 27 s)](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.1.0/kitten-onnx-vs-tflite.wav) or [download the offline player](https://github.com/mapo80/kitten-tts-xnnpack/releases/download/v0.1.0/listen.html) to switch between individual clips. Francesca, Alessandro, Giorgio and Davide each say “Benvenuti, che piacere avervi qui!” in that order. Each pair starts with the deployed ONNX version followed by TFLite INT8. The 24 kHz samples come from the first warm pass on the tablet. Only the pauses between clips were added.

## Generate a WAV

Use Node.js 22 or later. Download `kitten-runtime.zip`, `kitten-it-int8.zip` and `SHA256SUMS` from the same [GitHub release](https://github.com/mapo80/kitten-tts-xnnpack/releases/latest) into an empty directory. Verify the downloads and extract both archives there.

```sh
grep '  kitten-' SHA256SUMS | shasum -a 256 -c -
unzip kitten-runtime.zip
unzip kitten-it-int8.zip
node bin/kitten.mjs --voice francesca --text "Buongiorno, come stai?" --output hello.wav
```

The runtime has no npm dependencies. It writes mono PCM16, refuses to overwrite an existing file and prints initialization time, synthesis time and real-time factor. The default profile is `francesca`. Use lowercase voice names. Pass `--model-dir` to change the default `models/` directory.

The CLI normalizes Italian numbers, dates and currency, converts text to phonemes and splits long inputs at spaces when possible. Each segment has at most 150 phonetic symbols plus three boundary tokens. The conversion fixes the upstream speed input at 1.06. Long passages are synthesized in segments with independent gain and fades.

## What runs where

| Component | Purpose |
| --- | --- |
| [conversion](conversion/) | Calibration, graph lowering, verification and speaker quantization for one pinned Italian checkpoint |
| [runtime/kitten](runtime/kitten/) | Two-stage TFLite executor, integer speech kernels and native reference runner |
| [runtime/xnnrt](runtime/xnnrt/) | Standalone TFLite reader, partitioner, kernels and XNNPACK delegate logic extracted from the DocCornerNet deployment toolchain |
| [docker](docker/) | Pinned XNNPACK build with the original size patches, operator trimming and single-thread pthreadpool shim |
| [lib](lib/) and [bin](bin/) | Text processing, trusted asset checks, WAV output and CLI |
| [benchmark](benchmark/) | Per-request measurements, sizes, model structure, native traces and output hashes |

**Use the speech CLI for this model.** Its two dynamic subgraphs and 15 custom operator types require the supplied kernels. Stock TFLite without those registrations cannot execute it. The general xnnrt reader supports a subset of single-subgraph models. It is built separately so its additional operators and file system stay out of the speech WASM.

The encoder receives token IDs and a length-dependent prosody vector. It returns durations and two feature streams. The host expands them to frame resolution and passes them and the voice vectors to the decoder. The decoder emits 600 signed square-root codes per frame. The host expands each code to its signed square, trims boundary silence, fades and normalizes the signal.

The [graph audit](benchmark/graph.json) counts **867 INT8 and 320 INT32 tensors**, with no floating-point tensors or dequantization operators. INT32 handles token IDs, durations, biases and fixed-point constants. Kernels use wider accumulators. Quantization scales remain floating-point metadata. All **221 convolutions**, including pointwise projections, execute on XNNPACK. The **205 custom nodes** cover operations such as recurrent gates, attention, normalization and waveform reconstruction. The native reference uses TensorFlow Lite 2.20 with 54 encoder and 34 decoder XNNPACK partitions. The WASM executor calls the QS8/QC8W operators directly.

### Run another supported TFLite model

```sh
node dist/xnnrt-run.cjs model.tflite input.bin output.bin
```

Supply one raw file per input, followed by one destination per output, in tensor order. Inputs must exactly match shape and element type, with little-endian numeric data. Output files are replaced. The command prints the node and XNNPACK partition counts. The trimmed SDK covers the tested operator set. Unsupported graphs can fail at load or execution. Only use trusted models. The [smoke test](tests/xnnrt.py) builds a two-channel INT8 convolution, verifies the expected output and checks invalid input and model rejection.

## Convert and quantize from source

Run these commands at the root of a source checkout. The conversion environment was tested on macOS arm64 with Python 3.11.14. ONNX Runtime is used offline to measure activation ranges. Inference requires only the converted assets and the WASM runtime.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
hf download KittenML/kitten-tts-2-nano \
  kitten_tts_2_nano_it.onnx voices_it.npz vocab.json \
  --revision 0843ae614780b04e4260c91b601e374c4b81250d \
  --local-dir build/upstream
sh tools/convert.sh build/upstream
```

The [conversion script](tools/convert.sh) runs the following stages. Each can also be run independently after its prerequisites.

```sh
python conversion/calibrate.py build/upstream build/calibration
python conversion/convert.py build/upstream build/calibration
python conversion/verify.py build/calibration/kitten-it.tflite
python tests/size.py build/calibration/kitten-it.tflite
python conversion/package.py build/upstream build/calibration models
cmp models/sha256.json lib/approved.json
python tools/inspect_size.py models/kitten-it.tflite
```

1. Check the original graph and speaker pack by SHA-256. Collect ranges on eight Italian prompts across four voices. The last four [prompts](conversion/cases.json) are held out. The fixture contains the exact IDs and speed used in the test. Random noise is seeded.
2. Use per-output-channel signed weights, symmetric activations and INT32 convolution biases. Share ranges across the ten middle transformer passes. Equalize generator channels and compensate in downstream filters. Express linear layers as 1×1 convolutions and fold transposed convolution strides into channels followed by overlap-add.
3. Pack fixed-point lookup tables, reuse identical buffers and vectors, and export encoder and decoder signatures. Keep only the 153 reachable position and speaker rows.
4. Verify the graph, export the four signed-byte profiles and compare all inference assets with the approved release hashes.

The node indices are specific to [this KittenML revision](https://huggingface.co/KittenML/kitten-tts-2-nano/tree/0843ae614780b04e4260c91b601e374c4b81250d). Numerical libraries and CPU architectures can affect calibration. The CLI rejects a different graph hash before loading it. If regeneration differs, keep the release manifest intact and investigate the inputs and calibration environment. Use the matched release assets for the recorded results.

## Build both runtimes

With Emscripten 7.0.4 active, extract the optional `xnnpack-sdk.zip` release into the checkout and run the build.

```sh
unzip xnnpack-sdk.zip
sh tools/build.sh
```

To rebuild the SDK from upstream sources, run the following in a fresh checkout instead. The Docker stage exports headers and static libraries only.

```sh
docker buildx build --target export-xnnpack-libs \
  --output type=local,dest=build .
sh tools/build.sh
```

The measured build used the verified DocCornerNet SDK archives and Emscripten 7.0.4. The Docker recipe is included for rebuilds and was not rerun for this measurement. XNNPACK is pinned to `585e73e63cb35c8a416c83a48ca9ab79f7f7d45e`. The library uses SIMD128, single-thread execution, trimmed kernel tables and `-fno-slp-vectorize`. The final modules use LTO. The speech executor shares compatible packed pointwise operators, recycles temporary buffers, uses SIMD dot products for recurrent and attention projections and precomputes per-channel transforms for long time axes.

## Galaxy Tab S8 benchmark

Measured on 30 December 2026 on a Samsung SM-X706B running Android 16 and Chrome 159. The baseline was the existing browser deployment with four ONNX stages. The candidate used the same Italian text processing and lip timing adapter with the converted model. Both used one fresh worker per pass and one inference thread. A 3D avatar rendered throughout. Audio was synthesized locally with no replay, server inference or playback. An HTTP server on the development machine delivered assets over USB loopback with caching disabled. Initialization on a public network may differ.

Four passes ran in **A–B–B–A** order. Each pass initialized the first voice, synthesized the first phrase once outside the warm statistics, then synthesized all 16 phrase and voice combinations. Battery charge stayed at 30%. Reported battery temperature moved from 26.9 to 27.1 °C. These measurements cover one device and two passes per runtime.

| Metric | Deployed | TFLite + XNNPACK | Change |
| --- | ---: | ---: | ---: |
| Warm requests | 32 | 32 | — |
| Median initialization, ms | 2038.55 | 669.45 | -67.16% |
| Median cold total, ms | 3652.25 | 1563.75 | -57.18% |
| Warm median, ms | 1784.75 | 1088.95 | -38.99% |
| Warm mean, ms | 1677.0 | 992.78 | -40.80% |
| Warm p95, ms | 2475.5 | 1440.03 | -41.83% |
| Aggregate RTF | 0.5443 | 0.3253 | -40.24% |
| Total generated audio, s | 98.6 | 97.65 | -0.96% |
| Median rendered frames/s | 60.018 | 60.176 | +0.26% |

Initialization starts after importing the outer voice module. Cold time includes initialization, first-profile readiness and synthesis through the complete first WAV. Warm requests exclude profile preparation and include text processing, inference, WAV encoding and lip timing. The p95 uses linear interpolation. RTF is total wall time divided by total generated audio time. Lower is faster. Median frame rate uses the rendered frame count during each request.

| Pass | Engine | Init ms | First synthesis ms | Cold total ms | Warm mean ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Deployed | 1916.9 | 1458.7 | 3375.8 | 1596.3 |
| 2 | TFLite | 663.2 | 886.9 | 1551.4 | 986.09 |
| 3 | TFLite | 675.7 | 897.1 | 1576.1 | 999.46 |
| 4 | Deployed | 2160.2 | 1768.2 | 3928.7 | 1757.71 |

### All paired cases

Each time is the mean of two warm runs. Audio lengths use the first warm pass. The candidate was faster in **16 of 16** pairs.

- **8** Benvenuti, che piacere avervi qui!
- **9** Ha due possibilità, può scegliere ora oppure aspettare.
- **10** Il treno delle 17:45 parte dal binario tre.
- **11** Ciao!

| Prompt | Voice | Deployed ms | TFLite ms | Reduction | Deployed audio s | TFLite audio s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Francesca | 1420.7 | 847.15 | 40.4% | 2.675 | 2.7 |
| 8 | Alessandro | 1418.0 | 875.8 | 38.2% | 2.65 | 2.75 |
| 8 | Giorgio | 1452.85 | 881.65 | 39.3% | 2.725 | 2.75 |
| 8 | Davide | 1497.65 | 908.15 | 39.4% | 2.8 | 2.85 |
| 9 | Francesca | 2106.9 | 1267.2 | 39.9% | 4.1 | 3.95 |
| 9 | Alessandro | 2113.65 | 1285.7 | 39.2% | 4.1 | 4 |
| 9 | Giorgio | 2156.9 | 1291.55 | 40.1% | 4.15 | 4.025 |
| 9 | Davide | 2235.2 | 1328.7 | 40.6% | 4.275 | 4.175 |
| 10 | Francesca | 2380.9 | 1405.75 | 41.0% | 4.4 | 4.275 |
| 10 | Alessandro | 2353.75 | 1412.6 | 40.0% | 4.25 | 4.3 |
| 10 | Giorgio | 2403.15 | 1426.8 | 40.6% | 4.4 | 4.325 |
| 10 | Davide | 2436.85 | 1458.3 | 40.2% | 4.475 | 4.45 |
| 11 | Francesca | 693.75 | 372.55 | 46.3% | 1.075 | 1.075 |
| 11 | Alessandro | 716.55 | 369.95 | 48.4% | 1.075 | 1.075 |
| 11 | Giorgio | 724.55 | 379.0 | 47.7% | 1.1 | 1.075 |
| 11 | Davide | 720.7 | 373.6 | 48.2% | 1.05 | 1.05 |

**Quality limits.** The integer conversion changes the sound and timing of the original model. Mean absolute utterance duration difference was 60.94 ms. Word starts moved by 60.42 ms on average, with a maximum of 200 ms. Each captured WAV was checked for nonzero audio, valid duration and sample format. No perceptual listening score or speaker similarity score was measured. Byte equality below refers to builds of the converted model.

### Download footprint

Values are bytes. Gzip uses level 9 on each file separately. The complete package includes the four profiles, JavaScript and vocabulary. It excludes unrelated avatar assets, licensing files, the standalone command-line tools and the separate general xnnrt binary.

| Resource | Deployed raw | TFLite raw | Raw change | Deployed gzip | TFLite gzip | Gzip change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WASM only | 14,848,852 | 110,329 | -99.26% | 3,792,479 | 42,054 | -98.89% |
| Model only | 17,210,390 | 17,192,576 | -0.10% | 15,489,757 | 15,673,954 | +1.19% |
| WASM + model | 32,059,242 | 17,302,905 | -46.03% | 19,282,236 | 15,716,008 | -18.49% |
| Four voice profiles | 2,088,960 | 156,672 | -92.50% | 1,747,841 | 47,160 | -97.30% |
| JavaScript + vocabulary | 121,231 | 52,944 | -56.33% | 44,138 | 21,548 | -51.18% |
| **Complete browser package** | 34,269,433 | 17,512,521 | -48.90% | 21,074,215 | 15,784,716 | -25.10% |

The raw model saves only **17,814 bytes** against the deployed weights. Gzip costs **184,197 extra bytes** for the model alone. Most savings come from the specialized WASM and the four profiles. The original profiles contained 510 rows of 256 float32 values each. Each released profile has 153 rows of 256 signed bytes.

### Integrated widget check

The packaged widget uses the same WASM and model as the paired runs. Its versioned loader, integrity checks and JavaScript bring the [four-profile payload](benchmark/widget-sizes.json) to 17,513,059 bytes raw and 15,785,150 bytes with per-file gzip. This excludes the renderer and prerecorded waiting phrases.

In a separate Galaxy Tab S8 run, the example fetched one WASM file, one TFLite graph and the selected voice profile. Its first visible speech segment started 1.761 s after the button press. Rendering averaged 59.94 fps during playback. The test checked jaw movement, gestures, interruption and return to idle. The widget adapter reproduced all 16 reference WAVs byte for byte. This single interaction is separate from the paired throughput results.

### Why the first TFLite grew

The upstream ONNX checkpoint was already weight-quantized and occupied 17,364,795 bytes. Converting the remaining activations to INT8 reduces working data. It does little to shrink weights already stored at one byte each. The first integer export added repeated per-channel scale and zero-point arrays and large tables for nonlinear speech operations.

| Stored bytes | Initial TFLite | Shared vectors | Final TFLite |
| --- | ---: | ---: | ---: |
| Convolution weights | 15,365,822 | 15,365,822 | 15,365,822 |
| Recurrent weights | 786,432 | 786,432 | 786,432 |
| Convolution biases | 204,440 | 204,440 | 204,440 |
| Graph and metadata | 2,752,492 | 602,780 | 561,675 |
| Snake | 663,552 | 663,552 | 67,392 |
| Companding | 131,076 | 131,076 | 0 |
| Polar | 131,072 | 131,072 | 760 |
| Position embeddings | 65,536 | 65,536 | 19,584 |
| Excitation | 81,924 | 81,924 | 28,673 |
| Other constants | 157,798 | 157,798 | 157,798 |
| **Total** | 20,340,144 | 18,190,432 | 17,192,576 |

Sharing quantization vectors saved 2,149,712 bytes. The next pass saved another 997,856 bytes. Snake uses five ternary differences per byte and symmetry. Polar conversion uses integer thresholds verified over all 65,536 signed input pairs. An integer recurrence generates the companding map. Narrower excitation tables, reachable positions, shared shapes and removal of internal names account for the remainder. Convolution and recurrent weights stayed unchanged. The final model is **3,147,568 bytes smaller** than the first export.

## Reproduce the checks

After building and converting, run the following commands at the repository root.

```sh
npm test
python tests/size.py models/kitten-it.tflite
python tests/xnnrt.py
python tests/benchmark.py
node tests/parity.mjs
node tools/benchmark.mjs
```

- [Native execution plan](benchmark/native.txt) and [raw parity](benchmark/parity.txt) cover 16 cases. The native TensorFlow Lite runner and the browser binary produced identical token durations and signed waveform codes. All 16 captured TFLite WAVs remained byte-identical across the last size optimization.
- The [Node benchmark](benchmark/node.json) preloads each voice, runs each case once and verifies each WAV against its [tablet hash](benchmark/reference.json). On an Apple M2 Pro with Node 22.23.5 the mean was 666.32 ms and aggregate RTF was 0.2184. Node timing excludes the avatar and browser adapter.
- [Device requests](benchmark/tablet.json), [summary](benchmark/summary.json), [asset hashes](benchmark/sizes.json) and [model layout](benchmark/layout.json) preserve the measurements. The tablet host and the deployed baseline are external to this repository. The local benchmark exercises the released speech path. The Python benchmark test checks the recorded statistics.

## Create release assets

After verification, run `python tools/release.py` from the checkout with the SDK under `build/xnnpack/`. The script writes the model archive, runtime archive, optional SDK and checksums to `release/`. Generated assets and upstream weights stay outside version control.

## Licensing

See [LICENSE](LICENSE), [NOTICE](NOTICE), [xnnrt attribution](runtime/xnnrt/NOTICE) and [dependency licenses](licenses/). The Italian model and synthetic voice profiles are derived from KittenML KittenTTS 2 Nano under Apache-2.0. This conversion is independent of KittenML.
