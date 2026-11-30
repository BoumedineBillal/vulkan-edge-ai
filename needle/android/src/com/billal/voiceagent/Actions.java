// Actions.java - runs the tool calls Needle 3 returns: flashlight, open app, volume, alarm, call (dialer only).
// Author: Billal Boumedine - https://github.com/BoumedineBillal
package com.billal.voiceagent;

import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.database.Cursor;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.media.AudioManager;
import android.net.Uri;
import android.provider.AlarmClock;
import android.provider.ContactsContract;
import android.provider.MediaStore;
import android.provider.Settings;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.List;
import java.util.Locale;

final class Actions {
    private final Activity act;

    Actions(Activity act) {
        this.act = act;
    }

    // run every call of the list; returns one line per call saying what was done
    String run(JSONArray calls) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < calls.length(); i++) {
            JSONObject c = calls.optJSONObject(i);
            if (c == null) continue;
            String name = c.optString("name");
            JSONObject a = c.optJSONObject("arguments");
            if (a == null) a = new JSONObject();
            String r;
            try {
                r = one(name, a);
            } catch (Exception e) {
                r = name + ": failed (" + e.getMessage() + ")";
            }
            sb.append(r).append('\n');
        }
        return sb.toString().trim();
    }

    private String one(String name, JSONObject a) throws Exception {
        switch (name) {
            case "set_flashlight": return flashlight(a.optBoolean("on", true));
            case "open_app":       return openApp(a.optString("app"));
            case "set_volume":     return volume(a.optInt("level", 50));
            case "set_alarm":      return alarm(a.optInt("hour", 7), a.optInt("minute", 0), a.optString("label", ""));
            case "call_contact":   return call(a.optString("name"));
            default:               return name + ": unknown tool";
        }
    }

    // ---------------------------------------------------------------- flashlight (torch mode, no camera permission)
    private String flashlight(boolean on) throws Exception {
        CameraManager cm = (CameraManager) act.getSystemService(Activity.CAMERA_SERVICE);
        for (String id : cm.getCameraIdList()) {
            Boolean has = cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
            if (has != null && has) {
                cm.setTorchMode(id, on);
                return "flashlight " + (on ? "on" : "off");
            }
        }
        return "flashlight: no flash on this phone";
    }

    // ---------------------------------------------------------------- open app by its name
    private String openApp(String app) {
        String want = app.toLowerCase(Locale.ROOT).trim();
        // a few names with a system intent (they work whatever the app is called on this phone)
        Intent sys = null;
        if (want.equals("camera")) sys = new Intent(MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA);
        else if (want.equals("settings")) sys = new Intent(Settings.ACTION_SETTINGS);
        if (sys != null) {
            act.startActivity(sys);
            return "opened " + want;
        }
        // else: the launcher app whose label matches best (equal, then starts with, then contains)
        PackageManager pm = act.getPackageManager();
        Intent main = new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER);
        List<ResolveInfo> apps = pm.queryIntentActivities(main, 0);
        ResolveInfo best = null;
        int bestScore = 0;
        for (ResolveInfo ri : apps) {
            String label = ri.loadLabel(pm).toString().toLowerCase(Locale.ROOT);
            int s = label.equals(want) ? 3 : label.startsWith(want) ? 2 : label.contains(want) ? 1 : 0;
            if (s > bestScore) {
                bestScore = s;
                best = ri;
            }
        }
        if (best == null) return "open_app: no app named \"" + app + "\"";
        Intent go = pm.getLaunchIntentForPackage(best.activityInfo.packageName);
        if (go == null) return "open_app: cannot start " + best.activityInfo.packageName;
        act.startActivity(go);
        return "opened " + best.loadLabel(pm);
    }

    // ---------------------------------------------------------------- media volume in percent
    private String volume(int level) {
        level = Math.max(0, Math.min(100, level));
        AudioManager am = (AudioManager) act.getSystemService(Activity.AUDIO_SERVICE);
        int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
        int v = Math.round(level * max / 100f);
        am.setStreamVolume(AudioManager.STREAM_MUSIC, v, AudioManager.FLAG_SHOW_UI);
        return "volume " + level + "% (" + v + "/" + max + ")";
    }

    // ---------------------------------------------------------------- alarm (clock app, no UI)
    private String alarm(int hour, int minute, String label) {
        Intent i = new Intent(AlarmClock.ACTION_SET_ALARM)
                .putExtra(AlarmClock.EXTRA_HOUR, hour)
                .putExtra(AlarmClock.EXTRA_MINUTES, minute)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, true);
        if (!label.isEmpty()) i.putExtra(AlarmClock.EXTRA_MESSAGE, label);
        act.startActivity(i);
        return String.format(Locale.ROOT, "alarm set %02d:%02d", hour, minute);
    }

    // ---------------------------------------------------------------- call: only opens the dialer (ACTION_DIAL)
    private String call(String name) {
        String number = findNumber(name);
        Intent i = new Intent(Intent.ACTION_DIAL, Uri.parse(number != null ? "tel:" + Uri.encode(number) : "tel:"));
        act.startActivity(i);
        return number != null ? "dialer: " + name + " " + number : "dialer opened (no contact \"" + name + "\")";
    }

    // first phone number of a contact whose name matches (needs READ_CONTACTS, else null)
    private String findNumber(String name) {
        if (act.checkSelfPermission(android.Manifest.permission.READ_CONTACTS) != PackageManager.PERMISSION_GRANTED)
            return null;
        Uri uri = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Phone.CONTENT_FILTER_URI, Uri.encode(name));
        try (Cursor c = act.getContentResolver().query(uri,
                new String[]{ContactsContract.CommonDataKinds.Phone.NUMBER}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (Exception ignored) {
        }
        return null;
    }
}
