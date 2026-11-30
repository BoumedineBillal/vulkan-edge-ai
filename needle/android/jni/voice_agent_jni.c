// voice_agent_jni.c - the native side of the Android app: Kroko ASR (pieasr_vulkan) + Needle 3 (needle_agent).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
// SPDX-License-Identifier: Apache-2.0
//
// Java class com.billal.voiceagent.Native:
//   String init(String dir)          load both models from dir (files copied from the APK assets), "" = ok
//   String transcribe(short[] pcm)   16 kHz mono PCM16 -> text (greedy search, GPU for the big products)
//   String agent(String text)        text -> {"tool_call":[...],"prefill_ms":..,"decode_ms":..} (Needle on the GPU)
// All calls come from one Java worker thread, so there is no locking here.
#include <jni.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <android/log.h>

#include "needle_agent.h"
#include "pieasr/pieasr.h"

#define TAG "VoiceAgent"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

// ---------------------------------------------------------------- state (one of each, kept for the app's life)
static pieasr_model_t *g_asr;        // Kroko model (points into g_asr_bin)
static void *g_asr_bin;              // Kroko weights file in memory
static pieasr_fbank_t *g_fb;         // feature extractor
static nd_agent *g_agent;            // Needle 3 + tools prefix cache

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static void *zalloc(size_t n) { return calloc(1, n); }

// whole file in memory (malloc), NULL on error
static void *read_all(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc(*size);
    if (p && fread(p, 1, *size, f) != *size) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

// ---------------------------------------------------------------- init
JNIEXPORT jstring JNICALL Java_com_billal_voiceagent_Native_init(JNIEnv *env, jclass cls, jstring jdir) {
    (void)cls;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    char p[1024], err[256] = "";
    double t0 = now_ms();

    // 1) ASR: the shaders are found through these variables (the app has no "folder of the program")
    snprintf(p, sizeof p, "%s/cq_tiles.spv", dir);
    setenv("PIEASR_SPV", p, 1);
    snprintf(p, sizeof p, "%s/dense_tiles.spv", dir);
    setenv("PIEASR_DENSE_SPV", p, 1);
    // same configuration as the golden test: integer encoder, int16 where the chip uses it
    pieasr_opt_int = 1;
    pieasr_opt_i16 = PIEASR_I16_ALL;
    pieasr_opt_q8 = 2;
    size_t bs = 0;
    snprintf(p, sizeof p, "%s/kroko-en-q24-v1.bin", dir);
    g_asr_bin = read_all(p, &bs);
    g_asr = zalloc(pieasr_model_size());
    if (!g_asr_bin || pieasr_init(g_asr, g_asr_bin, bs, zalloc)) {
        snprintf(err, sizeof err, "ASR load failed (%s)", p);
        goto done;
    }
    g_fb = zalloc(pieasr_fbank_size());
    pieasr_fbank_init(g_fb);
    double t1 = now_ms();

    // 2) Needle 3 on the GPU (falls back to NULL if Vulkan is missing -> try the CPU)
    char model[1024], tools[1024];
    snprintf(model, sizeof model, "%s/needle3-q8.bin", dir);
    snprintf(tools, sizeof tools, "%s/phone_tools.json", dir);
    g_agent = nd_agent_new(model, tools, 1, dir);
    if (!g_agent) g_agent = nd_agent_new(model, tools, 0, dir);
    if (!g_agent) {
        snprintf(err, sizeof err, "Needle load failed (%s)", model);
        goto done;
    }
    LOGI("init: asr %.0f ms, needle %.0f ms (%s)", t1 - t0, now_ms() - t1, nd_agent_backend(g_agent));

done:
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    if (err[0]) LOGI("init error: %s", err);
    return (*env)->NewStringUTF(env, err);
}

// ---------------------------------------------------------------- speech -> text
JNIEXPORT jstring JNICALL Java_com_billal_voiceagent_Native_transcribe(JNIEnv *env, jclass cls, jshortArray jpcm) {
    (void)cls;
    if (!g_asr) return (*env)->NewStringUTF(env, "");
    int n = (*env)->GetArrayLength(env, jpcm);
    jshort *pcm = (*env)->GetShortArrayElements(env, jpcm, NULL);
    double t0 = now_ms();

    // features for the whole clip, then the padding of the last chunk (log(1e-10), as transcribe.c)
    int nf = pieasr_fbank_num_frames(n), nchunks = nf / PIEASR_CHUNK_STEP + 1;
    float *f = malloc(sizeof(float) * (size_t)(nf + PIEASR_CHUNK_IN) * PIEASR_MEL);
    pieasr_fbank_compute_pcm16(g_fb, (const int16_t *)pcm, n, f);
    (*env)->ReleaseShortArrayElements(env, jpcm, pcm, JNI_ABORT);
    for (int i = nf * PIEASR_MEL; i < (nf + PIEASR_CHUNK_IN) * PIEASR_MEL; i++) f[i] = -23.025850929940457f;

    // encoder chunk by chunk + greedy search
    pieasr_reset(g_asr);
    const char *const *tokens = pieasr_tokens(g_asr);
    static float enc[PIEASR_OUT_T * PIEASR_DIM];
    char text[4096] = "";
    for (int c = 0; c < nchunks; c++) {
        pieasr_encode_chunk(g_asr, f + (size_t)c * PIEASR_CHUNK_STEP * PIEASR_MEL, enc);
        int toks[PIEASR_OUT_T];
        pieasr_greedy_chunk(g_asr, enc, PIEASR_OUT_T, toks);
        for (int t = 0; t < PIEASR_OUT_T; t++)
            if (toks[t]) strncat(text, tokens[toks[t]], sizeof text - strlen(text) - 1);
    }
    free(f);
    // U+2581 (the word mark of the pieces) -> space
    for (char *q = text; *q; q++) {
        if ((unsigned char)q[0] == 0xE2 && (unsigned char)q[1] == 0x96 && (unsigned char)q[2] == 0x81) {
            q[0] = ' ';
            memmove(q + 1, q + 3, strlen(q + 3) + 1);
        }
    }
    const char *out = text[0] == ' ' ? text + 1 : text;
    LOGI("asr: %.2f s audio in %.0f ms: %s", n / 16000.0, now_ms() - t0, out);
    return (*env)->NewStringUTF(env, out);
}

// ---------------------------------------------------------------- text -> tool call
JNIEXPORT jstring JNICALL Java_com_billal_voiceagent_Native_agent(JNIEnv *env, jclass cls, jstring jtext) {
    (void)cls;
    if (!g_agent) return (*env)->NewStringUTF(env, "{\"error\":\"not loaded\"}");
    const char *text = (*env)->GetStringUTFChars(env, jtext, NULL);
    char call[4096], res[6144];
    nd_agent_stats st;
    int bad = nd_agent_run(g_agent, text, call, sizeof call, NULL, 0, &st);
    (*env)->ReleaseStringUTFChars(env, jtext, text);
    if (bad) return (*env)->NewStringUTF(env, "{\"error\":\"query too long\"}");
    // tool_call is already JSON (a list); null when the model answered without one
    snprintf(res, sizeof res,
             "{\"tool_call\":%s,\"backend\":\"%s\",\"query_tokens\":%d,\"prefill_ms\":%.0f,"
             "\"gen_tokens\":%d,\"decode_ms\":%.0f}",
             call[0] ? call : "null", nd_agent_backend(g_agent), st.prompt_tokens, st.prefill_ms, st.gen_tokens,
             st.decode_ms);
    LOGI("needle: %s", res);
    return (*env)->NewStringUTF(env, res);
}
