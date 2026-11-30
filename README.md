# vulkan-edge-ai

Small AI models running on a cheap phone GPU, written from scratch in C and Vulkan compute shaders.
No llama.cpp, no ML framework, no Android Studio project. Just C, GLSL and a few build scripts.

**TL;DR:** two small AI models, about 150 MB together, that let you control a phone with just your voice.
- a speech model turns your voice into text in real time
- a tool-calling model turns that text into actions
- a small program reads those actions and runs them on the phone

<p align="center">
  <img src="docs/demo.gif" alt="A voice command going through the app: microphone, Kroko ASR, Needle 3, Android action" width="100%">
</p>
<p align="center"><sub>One voice command going through the app, step by step. This is an animation drawn from the
real app layout and output format (<code>docs/make_demo_gif.py</code>), not a screen recording.</sub></p>

The phone I use is a Samsung A21s: Mali-G52 MP1 GPU, Vulkan 1.1, Android 12. It is a slow, low-end
phone, and that is the point. If it runs well here, it runs well almost anywhere.

I chose Vulkan because it is portable: the same shaders run on phone GPUs from any vendor,
on desktop GPUs, and even on a CPU through a software driver like SwiftShader.
I have only tested on the A21s so far.

The end result is a voice agent that works fully offline:

```
microphone -> Kroko ASR (speech to text) -> Needle 3 (text to tool call) -> Android action
"turn on the flashlight"                    {"name":"set_flashlight","arguments":{"on":true}}   -> torch on
```

Both models run on the phone GPU.

## What is inside

| Folder | What |
|---|---|
| [`vkcore/`](vkcore) | A small Vulkan compute helper (about 400 lines): open the GPU, make buffers, load a shader, run it. Both projects use it. |
| [`pieasr_vulkan/`](pieasr_vulkan) | Streaming speech recognition (Kroko Zipformer2, 2/4-bit weights). The integer matrix products run on the GPU and give the same bits as the CPU. |
| [`needle/`](needle) | Needle 3, a 121M tool-calling model, as a C engine with a full Vulkan forward pass. Plus the Android voice agent app. |
| `scripts/` | `android_env.ps1` (finds the SDK/NDK) and `get_models.ps1` (downloads the weights) |
| `build/` | Every build output goes here. Not in git. |

If you want the story (why it is built this way, what was hard, what the numbers mean), read
**[WALKTHROUGH.md](WALKTHROUGH.md)**.

## Results on the Mali-G52

| | CPU (4 big cores) | GPU |
|---|---|---|
| Kroko ASR, 15.8 s of audio | 32.8 s | **15.0 s** (faster than real time) |
| Needle 3, decode | 128 ms/token | **52 ms/token** |
| Needle 3, tools prompt (255 tokens, once at start) | 30.3 s | **11.5 s** |
| Needle 3, one query prefill (~10 tokens) | 1.0-1.6 s | **0.4-0.7 s** |

Correctness is checked against references, not by eye:

- ASR: GPU output is bit-exact with the CPU engine (`pieasr_vulkan/apps/test_golden.c`).
- Needle 3: the C engine matches the official JAX model token by token, and the GPU logits match the
  CPU logits within 0.0002 (`needle/apps/test_golden.c`).

## The models

### Speech recognition: Kroko, 71 MB -> 26.65 MB

The ASR is Kroko (65.7M parameters, streaming Zipformer2 transducer). I brought its weights down to
2 and 4 bits with integer-only math for a microcontroller. The method and the full evaluation are in
the paper [Streaming Speech Recognition on a Microcontroller: a 65.7M-Parameter Transducer in 2 and 4 Bits
on the ESP32-P4](https://arxiv.org/abs/2610.38739) (arXiv 2610.38739), and the code is in
[esp32-pie-asr](https://github.com/BoumedineBillal/esp32-pie-asr). This repo runs that same model on a phone GPU.

| | Weights | Size | WER test-clean | WER test-other |
|---|---|---|---|---|
| Kroko as released (sherpa-onnx) | int8 | 71 MB | 3.94 % | 9.17 % |
| 2/4-bit version (used here) | 2/4-bit | **26.65 MB** (2.7x smaller) | 4.34 % | 10.26 % |

WER on LibriSpeech, beam search with 4 hypotheses, numbers from the paper. The GPU engine here gives the
same bits as the engine measured in the paper (the golden test checks the beam-4 text), so its WER is
the same. I did not re-run the full test sets on the phone.

### Tool calling: Needle 3, 121M parameters

| | Size |
|---|---|
| Needle 3, official checkpoint (safetensors, 16-bit) | 242 MB |
| Needle 3, official Cactus binary (CQ2, 2-bit) | 29 MB |
| Needle 3, my int8 file for this engine | 125 MB |

How Needle 3 compares to bigger models on tool calls. These numbers are from the
[Needle 3 page](https://cactuscompute.com/needle) by Cactus-Compute (read from their Figure 2, so
+/- 0.5 points). They are not my measurements.

| Model | Params | Mobile Actions | DroidCall | BFCL v4 | Tool-call mean |
|---|---|---|---|---|---|
| **Needle 3** | **121M** | **86.0** | **47.0** | 50.2 | **61.1** |
| LFM2.5 230M | 230M | 69.3 | 11.5 | 46.3 | 41.0 |
| FunctionGemma 270M | 270M | 65.1 | 16.5 | 46.6 | 41.4 |
| LFM2.5 350M | 350M | 72.8 | 32.5 | 59.1 | 53.7 |
| Qwen3.5 0.8B | 0.8B | 76.0 | 28.0 | 56.8 | 52.5 |
| LFM2.5 1.2B | 1.2B | 82.4 | 35.5 | 62.0 | 58.9 |
| DeepSeek V4 Flash (cloud) | large | 88.4 | 60.5 | 77.2 | 75.4 |

Mobile Actions is the closest to this app (phone commands to Android intents). There Needle 3 beats
models up to 10x its size and is 2.4 points behind a large cloud model. My int8 engine gives the same
greedy tokens as the official float model on the golden test, but I did not re-run these benchmarks.

## Quick start

You need Windows with PowerShell, the Android SDK + NDK (the Android Studio default place is found
automatically, or set `ANDROID_HOME`), a phone with USB debugging, and Python with
`numpy safetensors sentencepiece` for the weight export. The APK build also needs a JDK 17 in `JAVA_HOME`.

```powershell
.\scripts\get_models.ps1                    # download the weights, build needle3-q8.bin

.\pieasr_vulkan\scripts\build_android.ps1   # ASR: build
.\pieasr_vulkan\scripts\run_phone.ps1       # ASR: golden test on the phone, GPU then CPU

.\needle\scripts\build_android.ps1          # Needle: build
.\needle\scripts\run_phone.ps1              # Needle: 5 queries on the phone, CPU then GPU

.\needle\android\build_apk.ps1              # the voice agent app: build + install
```

## Credits and licenses

- My code: Apache-2.0 (`LICENSE`).
- Needle 3 by [Cactus-Compute](https://huggingface.co/Cactus-Compute/needle3), Apache-2.0.
- Kroko ASR by [Banafo](https://huggingface.co/Banafo/Kroko-ASR), CC-BY-SA 4.0. The 2/4-bit version and
  the `pieasr` engine come from my [esp32-pie-asr](https://github.com/BoumedineBillal/esp32-pie-asr) project.
- Test audio: LibriSpeech dev-clean, CC-BY 4.0.

Billal Boumedine - https://github.com/BoumedineBillal
