# needle

Author: Billal Boumedine - https://github.com/BoumedineBillal

Needle 3 (Cactus-Compute, 121M parameters, text -> tool call JSON) in plain C, with its forward pass
on the phone GPU through Vulkan (`../vkcore`). No llama.cpp.
Plus an Android app: **microphone -> Kroko ASR (`../pieasr_vulkan`) -> Needle 3 -> phone action**, all on the phone.

Tested on a Samsung A21s (Mali-G52 MP1, Vulkan 1.1, Android 12).

## Layout

```
needle/
  engine/    C engine: model.c (load q8 file), tokenizer.c, prompt.c (tools prompt), forward.c (CPU)
  gpu/       needle_gpu.c + shaders/*.comp (the same forward pass on Vulkan)
  agent/     needle_agent.c: prompt cache + greedy decode + JSON extraction (CPU or GPU)
  apps/      needle_cli (text -> JSON), test_golden (C vs official JAX model)
  android/   the voice app (Java + JNI), build_apk.ps1 (no Gradle)
  tools/     export.py (safetensors -> q8 bin), golden.py (golden data), phone_tools.json
  scripts/   build_android.ps1, run_phone.ps1
  tests/     golden.bin
  models/    weights (not in git)
```

## What runs where

| Step | Where | File |
|---|---|---|
| tokenizer, tools prompt, greedy search, JSON | CPU | `engine/src/*.c`, `agent/needle_agent.c` |
| embedding, norms, Hadamard MLP, int8 mat-vec, attention, engram, logits | **GPU** | `gpu/shaders/*.comp`, `gpu/needle_gpu.c` |
| speech -> text (Kroko Zipformer2, 2/4-bit) | **GPU** + CPU | `../pieasr_vulkan` |
| action (flashlight, open app, volume, alarm, dialer) | Java | `android/src/.../Actions.java` |

Weights: int8, one scale per output row (`tools/export.py`). The tools prompt head (255 tokens) is run once
and saved; each query restores it and runs only its ~10 new tokens.

## Tests

`test_golden` compares with the official JAX model (float32, `tools/golden.py`): same prompt tokens,
same greedy tokens on every step, GPU vs CPU logits max diff 0.0002.

## Speed on the phone (Mali-G52)

`needle_cli`, 5 queries, all answers right:

| Backend | Prefix (255 tokens, once) | Query prefill | Decode |
|---|---|---|---|
| CPU | 30.3 s | 1.0-1.6 s | 128 ms/token |
| **GPU** | **11.5 s** | **0.4-0.7 s** | **52 ms/token** |

App, text queries from adb (GPU):

| Query | Tool call | Result |
|---|---|---|
| turn on the flashlight | `set_flashlight {"on":true}` | flashlight on |
| set the volume to 40 | `set_volume {"level":40}` | volume 40% |
| open youtube | `open_app {"app":"youtube"}` | opened YouTube |
| call mom | `call_contact {"name":"mom"}` | dialer with the contact's number |
| turn off the flashlight | `set_flashlight {"on":false}` | flashlight off |

App start: ASR load ~0.1-0.9 s, Needle load + prompt cache ~13-16 s. One query: ~1-4 s.

## Build and run

First get the weights: `..\scripts\get_models.ps1` (downloads Needle 3 from Hugging Face and runs
`tools/export.py`). `tools/golden.py` is only needed to remake `tests/golden.bin`; it needs JAX and the
official `cactus` package.

```powershell
.\scripts\build_android.ps1                 # -> ../build/needle/bin (test_golden, needle_cli, *.spv)
.\scripts\run_phone.ps1                     # 5 queries, CPU then GPU
.\scripts\run_phone.ps1 gpu "open youtube"  # one backend, own queries
.\android\build_apk.ps1                     # -> ../build/voice_agent/needle-voice.apk, then adb install
```

Test the app without speaking (quote the whole command, else the phone shell splits the text):

```powershell
adb shell "am start -n com.billal.voiceagent/.MainActivity -e query 'open youtube'"
adb logcat -s VoiceAgent
```

In the app: hold **Hold to talk**, speak, release. Or type a command and press **Run**.
"call" only opens the dialer (ACTION_DIAL), it never calls by itself.
