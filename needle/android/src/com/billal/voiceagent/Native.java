// Native.java - the C side of the app (libvoiceagent.so): Kroko ASR + Needle 3, both on the phone GPU.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
package com.billal.voiceagent;

final class Native {
    static {
        System.loadLibrary("voiceagent");
    }

    // load both models from dir; returns "" when ok, else an error message
    static native String init(String dir);

    // 16 kHz mono PCM16 -> text
    static native String transcribe(short[] pcm);

    // text -> {"tool_call":[{"name":..,"arguments":{..}}],"prefill_ms":..,"decode_ms":..}
    static native String agent(String text);

    private Native() {}
}
