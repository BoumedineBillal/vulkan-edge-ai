# Walkthrough

This is the story of the repo: what I wanted, how I built it step by step, what worked, what did
not, and how you can check the numbers yourself. It takes about 10 minutes to read.

Billal Boumedine - https://github.com/BoumedineBillal

## Where this comes from

For two years I worked on AI on microcontrollers (ESP32-P4). On a $5 chip with 768 KB of fast
RAM, nothing works by default. You have to know where every byte goes and every cycle is spent.
It forced me to learn the corners of optimization: quantization down to 2 bits, integer-only
math, memory tiling, hand-written SIMD. This project takes that experience to the next level
of hardware: phone GPUs.

## 1. The goal

I wanted to see how far a cheap phone GPU can go for real AI work, without big runtimes.
So the rules were:

- Plain C and Vulkan compute shaders. No llama.cpp, no ONNX Runtime, no TFLite.
- A low-end phone: Samsung A21s, Mali-G52 MP1 (one shader core), Vulkan 1.1, Android 12.
- Every GPU result must be checked against a reference, not just "looks right".
- The end product should be useful: a voice agent that turns speech into a phone action, offline.

I did it in three steps: a small Vulkan helper, then speech recognition, then a tool-calling model
and the app.

## 2. vkcore: the smallest Vulkan I could live with

Vulkan needs a lot of setup code. I did not want to repeat it in each project, so `vkcore/` wraps
only what compute needs: pick the GPU, create buffers (host visible, so no staging copies on a
phone with shared memory), load a SPIR-V file, bind buffers, dispatch, wait.

It is about 400 lines. Both projects use it, and in the app both models use it side by side.

One small thing that mattered: waiting on the fence. The normal wait sleeps, and on this phone the
wake-up costs about 0.2 ms. With hundreds of small calls per second that adds up, so `VKC_SPIN=1`
polls the fence instead.

## 3. pieasr_vulkan: speech recognition on the GPU

### Starting point

I already had `pieasr`, an integer-only engine for Kroko ASR (a streaming Zipformer2) that I wrote
for the ESP32-P4 microcontroller ([esp32-pie-asr](https://github.com/BoumedineBillal/esp32-pie-asr)).
Weights are 2 and 4 bits, activations are int8, and all the math is integer. That is good news for
a GPU port: integer math gives the same result in any order, so the GPU can match the CPU bit for bit.

The compression is written up in a paper
([arXiv 2610.38739](https://arxiv.org/abs/2610.38739)). In short:

| | Size | WER test-clean | WER test-other |
|---|---|---|---|
| Kroko as released (int8) | 71 MB | 3.94 % | 9.17 % |
| 2/4-bit version | 26.65 MB | 4.34 % | 10.26 % |

2.7x smaller for 0.4 points of WER on clean speech. Because the GPU port is bit-exact, these WERs hold
for the phone too.

### What I moved

Most of the time is in the big quantized matrix products. I added one hook in the engine
(`pq_tiles_offload`). When it is set, the products go to the GPU shader `cq_tiles.comp`. When it is
NULL, the original CPU code runs. Nothing else in the engine changed.

The test is strict: `test_golden` runs real LibriSpeech clips and the GPU output must be the same as
the CPU output, bit for bit.

### Making it fast

On 15.8 s of audio:

| Version | Time | Note |
|---|---|---|
| CPU only (4 cores) | 32.8 s | the starting point |
| GPU shader v3 | 23.4 s | tiles in shared memory |
| GPU shader v6 | **15.0 - 15.4 s** | no shared memory, 5-6 GMAC/s |

The surprise was shared memory. On a desktop GPU it is the first trick you use. On Mali, shared
memory goes through the same load/store cache as normal memory, so copying tiles into it was just
extra work plus barriers. v6 drops it: each thread reads straight from the buffers, and threads
that read the same input hit the cache. That took the shader from about 3 to 5-6 GMAC/s. The
history of each version is in the comment at the top of `cq_tiles.comp`.

At 15.0 s for 15.8 s of audio, it runs faster than real time on this phone.

### What did not work

I also moved the plain int8 products (front-end convolutions, joiner) with the same shader
(`-DDENSE`). They are still bit-exact, but there is no speed gain: about 1.4 GMAC/s, the same as the
CPU. Those matrices have few rows, so each call only fills a few workgroups and the call overhead
wins. I kept the code, but by default only products above 1M MACs go to the GPU.

## 4. Needle 3: a tool-calling model in C

### Why this model

Needle 3 from Cactus-Compute is a 121M model trained to turn a request plus a list of tools into a
JSON tool call. Small enough for this phone, and it does exactly what a voice agent needs.
It only exists as a JAX model, so I had to write the whole engine.

It is also strong for its size. On Mobile Actions (phone commands to Android intents), Cactus-Compute
reports 86.0 % for Needle 3 (121M), against 82.4 % for LFM2.5 1.2B, 76.0 % for Qwen3.5 0.8B and
88.4 % for DeepSeek V4 Flash in the cloud. The full table is in the [README](README.md#the-models).
My int8 file is 125 MB (the official checkpoint is 242 MB).

### The steps

1. **Export** (`tools/export.py`): read the safetensors, quantize every weight matrix to int8 with
   one scale per output row, and write one flat binary file (125 MB) with the tokenizer inside.
2. **C engine on the CPU** (`engine/`): SentencePiece tokenizer, the tools prompt format, and the
   forward pass (norms, attention, the Hadamard MLP, the engram part, logits).
3. **Golden test** (`tools/golden.py` + `apps/test_golden.c`): I ran the official JAX model in
   float32 and saved its prompt tokens and greedy tokens in `tests/golden.bin`. The C engine must
   give the same tokens on every step. Checking on the PC first means a bug is found in seconds,
   not after a slow push to the phone.
4. **GPU** (`gpu/`): the same forward pass as Vulkan shaders. The CPU only does the tokenizer, the
   greedy pick and the JSON. GPU and CPU logits match within 0.0002.
5. **Prompt cache** (`agent/`): the tools description is 255 tokens and is the same for every
   query. I run it once at start, save the attention cache, and each query starts from that copy.
   So a query only pays for its own ~10 tokens.

### Numbers

| | CPU | GPU |
|---|---|---|
| tools prompt, 255 tokens, once | 30.3 s | **11.5 s** |
| one query prefill | 1.0 - 1.6 s | **0.4 - 0.7 s** |
| decode | 128 ms/token | **52 ms/token** |

On 5 test queries, all answers are right on both backends.

## 5. The voice agent app

`needle/android/` is a small Android app: hold a button, speak, release. The audio goes to Kroko
ASR, the text goes to Needle 3, and the tool call becomes an action: flashlight, volume, open an
app, set an alarm, or open the dialer for a contact.

A few choices:

- **No Gradle, no Android Studio project.** `build_apk.ps1` runs the SDK tools directly:
  clang, glslc, javac, d8, aapt2, zipalign, apksigner. You can read the whole build in one file.
- **Models stored, not compressed, in the APK.** On first start the app copies them to its own
  folder once; because they are stored, the app knows each size and skips the copy next time.
- **Safety:** "call" opens the dialer (ACTION_DIAL) with the number filled in. It never places a
  call by itself. A small model can be wrong, so the last step stays with the user.

Tested from adb with text queries (flashlight on/off, volume 40, open youtube, call mom): all right.

## 6. Limits and what I would do next

Honest list:

- App start takes about 14 s, almost all of it the tools prompt. It could be saved to a file once
  after install and loaded in a moment.
- In the ASR, attention and the small products are still on the CPU.
- Weights are int8 on the GPU. fp16 activations or int4 weights would cut memory traffic,
  which is the real limit on this phone.
- Decode is one token at a time. Batching the small dense products, or fusing more shaders, would
  cut the call overhead.
- I tested the app with text queries from adb. I did not benchmark the microphone path, and the
  alarm action is not tested yet.

## 7. How to check it yourself

With an Android phone on USB (see the main [README](README.md) for setup):

```powershell
.\scripts\get_models.ps1                    # weights, checked by SHA-256
.\pieasr_vulkan\scripts\build_android.ps1
.\pieasr_vulkan\scripts\run_phone.ps1       # ASR golden test: GPU then CPU, same text, times
.\needle\scripts\build_android.ps1
.\needle\scripts\run_phone.ps1              # Needle: 5 queries, CPU then GPU
```

Good files to start reading:

| File | Why |
|---|---|
| `vkcore/src/vkcore.c` | all the Vulkan setup in one place |
| `pieasr_vulkan/gpu/shaders/cq_tiles.comp` | the 2/4-bit integer product shader |
| `needle/engine/src/forward.c` | the Needle 3 forward pass on the CPU, easy to follow |
| `needle/gpu/needle_gpu.c` | the same forward pass driven on Vulkan |
| `needle/agent/needle_agent.c` | prompt cache, greedy decode, JSON |
| `needle/android/build_apk.ps1` | the APK build without Gradle |
