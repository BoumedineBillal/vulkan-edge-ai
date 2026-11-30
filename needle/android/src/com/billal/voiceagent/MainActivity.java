// MainActivity.java - hold the button, speak, release: Kroko ASR -> Needle 3 -> phone action. All on the phone.
// Author: Billal Boumedine - https://github.com/BoumedineBillal
//
// Also from adb (no microphone needed):
//   adb shell "am start -n com.billal.voiceagent/.MainActivity -e query 'turn on the flashlight'"
// The results go to the screen and to logcat (tag VoiceAgent).
package com.billal.voiceagent;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.graphics.Color;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.MotionEvent;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "VoiceAgent";
    private static final int RATE = 16000;          // the ASR wants 16 kHz mono
    private static final int MAX_SECONDS = 10;      // longest recording

    // files copied from the APK assets to the app folder (the C code opens them by path)
    private static final String[] FILES = {
            "needle3-q8.bin", "phone_tools.json", "kroko-en-q24-v1.bin", "cq_tiles.spv", "dense_tiles.spv",
            "attn.spv", "attn_prep.spv", "embed.spv", "eng_gather.spv", "eng_mix.spv", "hada.spv", "matvec.spv",
            "mhc.spv", "norm.spv", "post_attn.spv"};

    private final ExecutorService worker = Executors.newSingleThreadExecutor();   // all native calls here
    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView status, log;
    private Button talk;
    private EditText input;
    private Actions actions;
    private volatile boolean ready, recording;
    private Thread recThread;
    private short[] pcm = new short[0];
    private int pcmLen;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        actions = new Actions(this);
        buildUi();
        // microphone (needed) and contacts (to find a number for "call ...")
        requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO, Manifest.permission.READ_CONTACTS}, 1);
        setStatus("loading models (first start copies ~150 MB)...");
        worker.execute(this::load);
        handleIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        handleIntent(i);
    }

    // adb test path: -e query "text" runs the text without the microphone (queued after the load)
    private void handleIntent(Intent i) {
        String q = i != null ? i.getStringExtra("query") : null;
        if (q != null && !q.isEmpty()) worker.execute(() -> runText(q, 0));
    }

    // ---------------------------------------------------------------- UI (built in code: no resources needed)
    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(32, 48, 32, 32);
        root.setBackgroundColor(Color.WHITE);

        TextView title = new TextView(this);
        title.setText("Needle 3 voice agent");
        title.setTextSize(22);
        title.setTextColor(Color.BLACK);
        root.addView(title);

        status = new TextView(this);
        status.setTextSize(14);
        status.setTextColor(Color.DKGRAY);
        root.addView(status);

        talk = new Button(this);
        talk.setText("Hold to talk");
        talk.setTextSize(22);
        talk.setMinHeight(260);
        talk.setOnTouchListener((v, e) -> {
            if (!ready) return true;
            if (e.getAction() == MotionEvent.ACTION_DOWN) startRec();
            else if (e.getAction() == MotionEvent.ACTION_UP || e.getAction() == MotionEvent.ACTION_CANCEL) stopRec();
            return true;
        });
        root.addView(talk);

        // typed text, for tests without speaking
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        input = new EditText(this);
        input.setHint("or type: open youtube");
        input.setTextColor(Color.BLACK);
        row.addView(input, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        Button go = new Button(this);
        go.setText("Run");
        go.setOnClickListener(v -> {
            String t = input.getText().toString().trim();
            if (ready && !t.isEmpty()) worker.execute(() -> runText(t, 0));
        });
        row.addView(go);
        root.addView(row);

        ScrollView sv = new ScrollView(this);
        log = new TextView(this);
        log.setTextSize(13);
        log.setTextColor(Color.BLACK);
        log.setGravity(Gravity.TOP);
        sv.addView(log);
        root.addView(sv, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(root);
    }

    private void setStatus(String s) {
        ui.post(() -> status.setText(s));
    }

    private void addLog(String s) {
        Log.i(TAG, s);
        ui.post(() -> log.setText(s + "\n\n" + log.getText()));
    }

    // ---------------------------------------------------------------- load (worker thread)
    private void load() {
        try {
            File dir = getFilesDir();
            long t0 = System.currentTimeMillis();
            copyAssets(dir);
            long t1 = System.currentTimeMillis();
            String err = Native.init(dir.getAbsolutePath());
            long t2 = System.currentTimeMillis();
            if (!err.isEmpty()) {
                setStatus("error: " + err);
                return;
            }
            ready = true;
            setStatus("ready (copy " + (t1 - t0) + " ms, models " + (t2 - t1) + " ms). Hold the button and speak.");
            Log.i(TAG, "ready");
        } catch (Exception e) {
            setStatus("error: " + e);
        }
    }

    // copy each asset once (same size = already there)
    private void copyAssets(File dir) throws Exception {
        AssetManager am = getAssets();
        byte[] buf = new byte[1 << 20];
        for (String name : FILES) {
            File f = new File(dir, name);
            long size;
            try (android.content.res.AssetFileDescriptor fd = am.openFd(name)) {
                size = fd.getLength();   // assets are stored uncompressed (build_apk.ps1), so the size is known
            } catch (Exception e) {
                size = -1;               // unknown size: always copy
            }
            if (f.exists() && f.length() == size) continue;
            setStatus("copying " + name + " ...");
            try (InputStream in = am.open(name); OutputStream out = new FileOutputStream(f)) {
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            }
        }
    }

    // ---------------------------------------------------------------- microphone
    private void startRec() {
        if (recording) return;
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            setStatus("no microphone permission");
            return;
        }
        recording = true;
        talk.setText("Listening... release to run");
        pcm = new short[RATE * MAX_SECONDS];
        pcmLen = 0;
        recThread = new Thread(() -> {
            int min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            AudioRecord rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min, RATE));
            rec.startRecording();
            while (recording && pcmLen < pcm.length) {
                int n = rec.read(pcm, pcmLen, Math.min(1600, pcm.length - pcmLen));   // 100 ms reads
                if (n > 0) pcmLen += n;
            }
            rec.stop();
            rec.release();
        });
        recThread.start();
    }

    private void stopRec() {
        if (!recording) return;
        recording = false;
        talk.setText("Hold to talk");
        try {
            recThread.join();
        } catch (InterruptedException ignored) {
        }
        final short[] clip = java.util.Arrays.copyOf(pcm, pcmLen);
        worker.execute(() -> runAudio(clip));
    }

    // ---------------------------------------------------------------- the pipeline (worker thread)
    private void runAudio(short[] clip) {
        if (clip.length < RATE / 4) {
            setStatus("too short, hold the button while you speak");
            return;
        }
        setStatus("recognizing " + String.format("%.1f", clip.length / (float) RATE) + " s ...");
        long t0 = System.currentTimeMillis();
        String text = Native.transcribe(clip);
        long asrMs = System.currentTimeMillis() - t0;
        if (text.trim().isEmpty()) {
            setStatus("heard nothing");
            return;
        }
        runText(text, asrMs);
    }

    private void runText(String text, long asrMs) {
        if (!ready) return;
        setStatus("thinking: " + text);
        long t0 = System.currentTimeMillis();
        String res = Native.agent(text);
        long agentMs = System.currentTimeMillis() - t0;
        String done;
        JSONArray calls = null;
        try {
            JSONObject o = new JSONObject(res);
            calls = o.optJSONArray("tool_call");
        } catch (Exception e) {
            Log.w(TAG, "bad json: " + res);
        }
        if (calls != null) {
            final JSONArray c = calls;
            final String[] r = new String[1];
            // actions start activities / touch the UI: run them on the main thread and wait
            final Object lock = new Object();
            synchronized (lock) {
                ui.post(() -> {
                    synchronized (lock) {
                        r[0] = actions.run(c);
                        lock.notify();
                    }
                });
                try {
                    lock.wait(5000);
                } catch (InterruptedException ignored) {
                }
            }
            done = r[0];
        } else {
            done = "(no tool call)";
        }
        String line = "\"" + text + "\"\n" + (calls != null ? calls.toString() : "null") + "\n-> " + done
                + "\n" + (asrMs > 0 ? "ASR " + asrMs + " ms, " : "") + "Needle " + agentMs + " ms  " + res;
        addLog(line);
        setStatus("ready. Hold the button and speak.");
    }
}
