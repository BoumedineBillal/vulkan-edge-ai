# make_demo_gif.py - draws docs/demo.gif, the animation at the top of the README.
# Author: Billal Boumedine - https://github.com/BoumedineBillal
#
#   python docs/make_demo_gif.py
#
# It shows one voice command going through the app: microphone, Kroko ASR, Needle 3, Android action.
# It is drawn with Pillow, it is not a screen recording. The phone screen copies the real app layout
# (needle/android/src/com/billal/voiceagent/MainActivity.java), the JSON is the format Needle 3
# returns, and the result lines are the strings Actions.java prints.
# Frames are drawn at 2x and scaled down (smooth edges). If ffmpeg is on the PATH it makes the GIF
# palette (better colors), else Pillow does it.
import math
import os
import random
import shutil
import subprocess
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_GIF = os.path.join(HERE, "demo.gif")
FRAMES_DIR = os.path.join(REPO, "build", "demo_frames")   # build/ is not in git

W, H = 960, 540        # final size
S = 2                  # draw at 2x, then scale down
FPS = 15

# ---------------------------------------------------------------- colors (GitHub dark style)
BG = (13, 17, 23)
PANEL = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
DIM = (139, 148, 158)
FAINT = (72, 79, 88)
BLUE = (88, 166, 255)      # microphone
GREEN = (63, 185, 80)      # ASR
PURPLE = (210, 168, 255)   # Needle 3
AMBER = (240, 183, 47)     # action
WHITE = (255, 255, 255)

# ---------------------------------------------------------------- fonts (Windows fonts, DejaVu as fallback)
FONT_FILES = {
    "ui": ["segoeui.ttf", "DejaVuSans.ttf"],
    "semi": ["seguisb.ttf", "DejaVuSans-Bold.ttf"],
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf"],
    "mono": ["consola.ttf", "DejaVuSansMono.ttf"],
    "monob": ["consolab.ttf", "DejaVuSansMono-Bold.ttf"],
}
_fonts = {}


def F(kind, size):
    """font of this kind at this size (size in 1x pixels)"""
    key = (kind, size)
    if key not in _fonts:
        for name in FONT_FILES[kind]:
            for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", ""):
                try:
                    _fonts[key] = ImageFont.truetype(os.path.join(d, name), int(size * S))
                    break
                except OSError:
                    continue
            if key in _fonts:
                break
        else:
            sys.exit("no font found for " + kind)
    return _fonts[key]


# ---------------------------------------------------------------- small helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def seg(t, a, b):
    """0 before a, 1 after b, linear in between"""
    return clamp((t - a) / (b - a))


def ease(x):
    """smooth start and stop"""
    return x * x * (3 - 2 * x)


def mix(c1, c2, a):
    """color between c1 (a=0) and c2 (a=1)"""
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * a)) for i in range(3))


def sc(*v):
    """1x coordinates to 2x"""
    return [x * S for x in v]


def rrect(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(sc(*box), radius=r * S, fill=fill, outline=outline, width=int(width * S))


def text(d, xy, s, font, fill, anchor="la"):
    d.text(sc(*xy), s, font=font, fill=fill, anchor=anchor)


def text_w(s, font):
    """width of a string in 1x pixels"""
    return font.getlength(s) / S


# ---------------------------------------------------------------- the two voice commands
# tokens: how the JSON comes out of Needle 3, piece by piece (greedy decode, one token per step)
SCENES = [
    dict(said="turn on the flashlight",
         tokens=['{"', 'name', '":"', 'set', '_fl', 'ashlight', '","', 'arguments', '":{"', 'on', '":',
                 'true', '}}'],
         call='[{"name":"set_flashlight","arguments":{"on":true}}]',
         done="flashlight on", rec=1.9, effect="torch"),
    dict(said="set the volume to forty",
         tokens=['{"', 'name', '":"', 'set', '_volume', '","', 'arguments', '":{"', 'level', '":',
                 '40', '}}'],
         call='[{"name":"set_volume","arguments":{"level":40}}]',
         done="volume 40%", rec=2.1, effect="volume"),
]
SCENE_LEN = 8.6        # seconds per command

# ---------------------------------------------------------------- layout (1x pixels)
PHONE = (40, 34, 300, 512)                 # phone body
SCREEN = (50, 44, 290, 502)                # its screen
BUTTON = (62, 118, 278, 186)               # "Hold to talk"
CARD_X0, CARD_X1 = 352, 932
CARD_H, CARD_GAP, CARD_Y0 = 96, 14, 66
CARDS = [CARD_Y0 + i * (CARD_H + CARD_GAP) for i in range(4)]
BUS_X = 330                                # vertical line that links the cards
CARD_COLORS = [BLUE, GREEN, PURPLE, AMBER]


def card_cy(i):
    return CARDS[i] + CARD_H / 2


# ---------------------------------------------------------------- the timeline of one command
def phases(sc_):
    """times (seconds from the scene start) of each step"""
    p = {}
    p["press"] = 0.6
    p["release"] = p["press"] + sc_["rec"]
    p["to_asr"] = (p["release"], p["release"] + 0.35)       # packet: mic card to ASR card
    p["asr"] = (p["to_asr"][1], p["to_asr"][1] + 1.0)        # words come out
    p["to_ndl"] = (p["asr"][1], p["asr"][1] + 0.35)
    p["ndl"] = (p["to_ndl"][1], p["to_ndl"][1] + 1.5)        # tokens come out
    p["to_act"] = (p["ndl"][1], p["ndl"][1] + 0.35)
    p["act"] = p["to_act"][1]                                # action runs
    p["back"] = (p["act"], p["act"] + 0.35)                  # packet back to the phone
    p["fade"] = (SCENE_LEN - 0.45, SCENE_LEN)                # clear everything for the next command
    return p


def card_state(i, t, p):
    """0 = waiting, 1 = running, 2 = done"""
    spans = [(p["press"], p["release"]), p["asr"], p["ndl"], (p["act"], p["act"] + 0.6)]
    a, b = spans[i]
    if t < a:
        return 0
    return 1 if t < b else 2


# ---------------------------------------------------------------- fake speech for the waveform
_rng = random.Random(7)
_noise = [_rng.random() for _ in range(4000)]


def speech_amp(x):
    """speech-like loudness at time x (syllables of about 0.18 s)"""
    syl = abs(math.sin(x * math.pi / 0.18)) ** 0.7
    word = 0.55 + 0.45 * abs(math.sin(x * math.pi / 0.62 + 0.4))
    n = _noise[int(x * 60) % len(_noise)]
    return clamp(syl * word * (0.55 + 0.45 * n))


# ---------------------------------------------------------------- glyphs inside the card circles
def glyph(d, i, cx, cy, col):
    if i == 0:   # microphone
        rrect(d, (cx - 5, cy - 12, cx + 5, cy + 3), 5, fill=col)
        d.arc(sc(cx - 9, cy - 7, cx + 9, cy + 8), 0, 180, fill=col, width=2 * S)
        d.line(sc(cx, cy + 8, cx, cy + 12), fill=col, width=2 * S)
        d.line(sc(cx - 5, cy + 12, cx + 5, cy + 12), fill=col, width=2 * S)
    elif i == 1:   # speech to text
        text(d, (cx, cy + 1), "Aa", F("bold", 15), col, "mm")
    elif i == 2:   # JSON
        text(d, (cx, cy), "{ }", F("monob", 15), col, "mm")
    else:   # lightning
        pts = [(cx + 3, cy - 13), (cx - 7, cy + 2), (cx - 1, cy + 2), (cx - 4, cy + 13), (cx + 7, cy - 3),
               (cx + 1, cy - 3)]
        d.polygon([(x * S, y * S) for x, y in pts], fill=col)


# ---------------------------------------------------------------- one card on the right
CARD_TEXT = [
    ("Microphone", "16 kHz mono, recorded while you hold the button"),
    ("Kroko ASR", "streaming Zipformer2  |  65.7M params  |  2/4-bit weights, 26.65 MB"),
    ("Needle 3", "tool-calling model  |  121M params  |  int8  |  greedy decode"),
    ("Android action", "the tool call becomes an intent, nothing leaves the phone"),
]
CARD_TAG = ["AudioRecord", "Vulkan  Mali-G52", "Vulkan  Mali-G52", "Java"]


def draw_card(d, glow, i, t, p, sc_, fade):
    y0, y1 = CARDS[i], CARDS[i] + CARD_H
    col = CARD_COLORS[i]
    st = card_state(i, t, p)
    live = st == 1
    # frame: brighter when running, a soft colored glow around it
    rrect(d, (CARD_X0, y0, CARD_X1, y1), 12, fill=PANEL,
          outline=mix(BORDER, col, 0.9 if live else (0.35 if st == 2 else 0.0)), width=1.5)
    if live:
        pulse = 0.65 + 0.35 * math.sin(t * 7)
        gd = ImageDraw.Draw(glow)
        gd.rounded_rectangle((CARD_X0 - 2, y0 - 2, CARD_X1 + 2, y1 + 2), radius=13,
                             outline=mix(BG, col, 0.85 * pulse), width=4)
    # left circle with the stage glyph
    cx, cy = CARD_X0 + 34, y0 + 34
    d.ellipse(sc(cx - 20, cy - 20, cx + 20, cy + 20), fill=mix(PANEL, col, 0.16 if st else 0.07),
              outline=mix(PANEL, col, 0.8 if st else 0.3), width=S)
    glyph(d, i, cx, cy, col if st else mix(PANEL, col, 0.5))
    text(d, (cx, y0 + 74), str(i + 1), F("semi", 10), DIM, "mm")
    # title, details, tags
    tx = CARD_X0 + 70
    text(d, (tx, y0 + 12), CARD_TEXT[i][0], F("semi", 16), TEXT if st else mix(PANEL, TEXT, 0.75))
    text(d, (tx, y0 + 35), CARD_TEXT[i][1], F("ui", 11.5), DIM)
    tag = CARD_TAG[i]
    tf = F("semi", 10)
    tw = text_w(tag, tf)
    rx = CARD_X1 - 14
    rrect(d, (rx - tw - 16, y0 + 12, rx, y0 + 30), 9, fill=mix(PANEL, col, 0.12), outline=mix(PANEL, col, 0.45))
    text(d, (rx - tw / 2 - 8, y0 + 21), tag, tf, mix(PANEL, col, 0.95), "mm")
    # state on the right, under the tag
    label = ["waiting", "running", "done"][st]
    lc = [FAINT, col, mix(DIM, GREEN, 0.6)][st]
    text(d, (rx, y0 + 41), label, F("semi", 10), lc, "ra")

    # live content on the bottom line
    cy2 = y0 + 74
    a = 1.0 - fade
    if i == 0:
        draw_wave(d, tx, CARD_X1 - 18, cy2, t, p, a)
    elif i == 1:
        n = len(sc_["said"].split())
        k = int(seg(t, *p["asr"]) * n + 0.0001)
        if t >= p["asr"][0]:
            s = " ".join(sc_["said"].split()[:k])
            f = F("mono", 15)
            text(d, (tx, cy2), s, f, mix(PANEL, TEXT, a), "lm")
            if st == 1 and int(t * 4) % 2 == 0:   # blinking cursor while it runs
                x = tx + text_w(s + (" " if s else ""), f)
                d.rectangle(sc(x, cy2 - 8, x + 7, cy2 + 8), fill=mix(PANEL, col, a))
    elif i == 2:
        toks = sc_["tokens"]
        k = int(seg(t, *p["ndl"]) * len(toks) + 0.0001)
        if t >= p["ndl"][0]:
            draw_json(d, tx, cy2, toks[:k], a, st == 1, t)
            if st >= 1:
                txt = "%d tokens" % k
                text(d, (CARD_X1 - 14, cy2), txt, F("mono", 11), mix(PANEL, DIM, a), "rm")
    else:
        if t >= p["act"]:
            k = ease(seg(t, p["act"], p["act"] + 0.3))
            name = sc_["call"].split('"name":"')[1].split('"')[0]
            args = {"torch": "on=true", "volume": "level=40"}[sc_["effect"]]
            f = F("mono", 15)
            s1 = "%s(%s)" % (name, args)
            text(d, (tx, cy2), s1, f, mix(PANEL, AMBER, a * k), "lm")
            x = tx + text_w(s1, f) + 18
            # a check mark and what the app reports
            d.line(sc(x, cy2, x + 5, cy2 + 5, x + 14, cy2 - 6), fill=mix(PANEL, GREEN, a * k), width=int(2.5 * S),
                   joint="curve")
            text(d, (x + 24, cy2), sc_["done"], F("semi", 15), mix(PANEL, TEXT, a * k), "lm")


def draw_wave(d, x0, x1, cy, t, p, a):
    """scrolling bars: loud while recording, almost flat otherwise"""
    n = 64
    step = (x1 - x0) / n
    for j in range(n):
        tt = t - (n - 1 - j) * 0.035                 # time of this bar
        rec = p["press"] <= tt <= p["release"]
        amp = speech_amp(tt - p["press"]) if rec else 0.04 + 0.03 * _noise[int(abs(tt) * 40 + j) % 4000]
        # soften the start and the end of the recording
        amp *= 1.0 if not rec else clamp((tt - p["press"]) / 0.12) * clamp((p["release"] - tt) / 0.12)
        h = 2 + amp * 15
        x = x0 + j * step
        c = mix(PANEL, BLUE if rec else FAINT, a * (0.45 + 0.55 * j / n))
        rrect(d, (x, cy - h, x + step * 0.55, cy + h), 1.5, fill=c)


JSON_KEYS = {"name", "arguments", "on", "level"}


def draw_json(d, x, cy, toks, a, running, t):
    """tokens with light syntax colors; the newest token is highlighted"""
    f = F("mono", 15)
    for j, tk in enumerate(toks):
        core = tk.strip('{}":,')
        if core in JSON_KEYS:
            c = (121, 192, 255)
        elif core in ("true", "40"):
            c = (255, 166, 87)
        elif core and core[0].isalpha() or core.startswith("_"):
            c = (165, 214, 255)
        else:
            c = DIM
        if running and j == len(toks) - 1:      # the token that just came out
            w = text_w(tk, f)
            rrect(d, (x - 1, cy - 11, x + w + 1, cy + 11), 3, fill=mix(PANEL, PURPLE, 0.28 * a))
            c = WHITE
        text(d, (x, cy), tk, f, mix(PANEL, c, a), "lm")
        x += text_w(tk, f)
    if running and int(t * 4) % 2 == 0:
        d.rectangle(sc(x + 1, cy - 8, x + 8, cy + 8), fill=mix(PANEL, PURPLE, a))


# ---------------------------------------------------------------- lines between the parts, and moving packets
def paths():
    out = []
    # phone (right side of the button) to the microphone card
    out.append([(PHONE[2], card_cy(0)), (CARD_X0, card_cy(0))])
    # card i to card i+1 along the bus
    for i in range(3):
        out.append([(CARD_X0, card_cy(i)), (BUS_X, card_cy(i)), (BUS_X, card_cy(i + 1)), (CARD_X0, card_cy(i + 1))])
    # action card back to the phone
    out.append([(CARD_X0, card_cy(3)), (PHONE[2], card_cy(3))])
    return out


PATHS = paths()


def point_on(path, u):
    """point at fraction u of the path length"""
    lens = [math.dist(path[k], path[k + 1]) for k in range(len(path) - 1)]
    s = u * sum(lens)
    for k, L in enumerate(lens):
        if s <= L or k == len(lens) - 1:
            f = 0 if L == 0 else clamp(s / L)
            return (path[k][0] + (path[k + 1][0] - path[k][0]) * f, path[k][1] + (path[k + 1][1] - path[k][1]) * f)
        s -= L


def draw_links(d, glow, t, p):
    gd = ImageDraw.Draw(glow)
    spans = [None, p["to_asr"], p["to_ndl"], p["to_act"], p["back"]]
    cols = [BLUE, GREEN, PURPLE, AMBER, AMBER]
    for k, path in enumerate(PATHS):
        d.line([(x * S, y * S) for x, y in path], fill=BORDER, width=int(1.5 * S), joint="curve")
        if k == 0:
            # audio flows while the button is held: a row of dots
            if p["press"] <= t <= p["release"] + 0.2:
                for m in range(4):
                    u = ((t * 1.6 + m / 4) % 1.0)
                    x, y = point_on(path, u)
                    d.ellipse(sc(x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=BLUE)
                    gd.ellipse((x - 6, y - 6, x + 6, y + 6), fill=mix(BG, BLUE, 0.8))
            continue
        a, b = spans[k]
        if a <= t <= b + 0.15:
            u = ease(seg(t, a, b))
            # lit trail behind the packet
            trail = [point_on(path, max(0.0, u - 0.05 * q)) for q in range(8)]
            d.line([(x * S, y * S) for x, y in trail], fill=cols[k], width=int(2 * S), joint="curve")
            x, y = point_on(path, u)
            d.ellipse(sc(x - 4, y - 4, x + 4, y + 4), fill=WHITE)
            gd.ellipse((x - 10, y - 10, x + 10, y + 10), fill=cols[k])


# ---------------------------------------------------------------- the phone and the app screen
def draw_phone(d, t, p, sc_, fade, prev_vol):
    # body, side buttons, screen
    rrect(d, PHONE, 30, fill=(28, 31, 36), outline=(70, 76, 84), width=1.5)
    for y, h in ((120, 44), (176, 28)):
        rrect(d, (PHONE[2] - 1, y, PHONE[2] + 3, y + h), 2, fill=(70, 76, 84))
    rrect(d, SCREEN, 22, fill=WHITE)
    x0, y0, x1, y1 = SCREEN
    a = 1.0 - fade

    # status bar: time, camera hole, battery, torch icon when it is on
    text(d, (x0 + 22, y0 + 12), "9:41", F("semi", 9), (40, 40, 40), "lm")
    d.ellipse(sc((x0 + x1) / 2 - 5, y0 + 7, (x0 + x1) / 2 + 5, y0 + 17), fill=(20, 20, 20))
    rrect(d, (x1 - 38, y0 + 8, x1 - 20, y0 + 16), 2, outline=(60, 60, 60), width=1)
    d.rectangle(sc(x1 - 36, y0 + 10, x1 - 25, y0 + 14), fill=(60, 60, 60))
    torch_on = sc_["effect"] == "torch" and t >= p["act"] + 0.05 and fade < 0.5
    if torch_on:
        tx, ty = x1 - 52, y0 + 12
        d.polygon([(v * S) for v in (tx - 4, ty - 5, tx + 4, ty - 5, tx + 2, ty + 1, tx - 2, ty + 1)], fill=(30, 30, 30))
        d.rectangle(sc(tx - 2, ty + 1, tx + 2, ty + 6), fill=(30, 30, 30))

    # app: title and status line
    pad = 12
    text(d, (x0 + pad, y0 + 34), "Needle 3 voice agent", F("ui", 15), (0, 0, 0))
    if t < p["press"] or t >= p["act"] + 0.1:
        status = "ready. Hold the button and speak."
    elif t < p["release"]:
        status = "ready. Hold the button and speak."
    elif t < p["to_ndl"][0]:
        status = "recognizing %.1f s ..." % sc_["rec"]
    else:
        status = "thinking: " + sc_["said"]
    text(d, (x0 + pad, y0 + 58), status, F("ui", 9.5), (80, 80, 80))

    # the big button; pressed while recording
    held = p["press"] <= t < p["release"]
    rrect(d, BUTTON, 6, fill=(205, 222, 248) if held else (226, 226, 226))
    bx, by = (BUTTON[0] + BUTTON[2]) / 2, (BUTTON[1] + BUTTON[3]) / 2
    if held:
        text(d, (bx, by), "Listening... release to run", F("ui", 11.5), (20, 60, 140), "mm")
    else:
        text(d, (bx, by), "Hold to talk", F("ui", 17), (30, 30, 30), "mm")
    # the finger: a soft gray dot with a ripple
    if p["press"] - 0.25 <= t < p["release"] + 0.15:
        fx, fy = bx + 72, by + 20
        k = seg(t, p["press"] - 0.25, p["press"])
        r = 13 + 5 * (1 - k)
        d.ellipse(sc(fx - r, fy - r, fx + r, fy + r), fill=(150, 150, 150) if held else (185, 185, 185))
        if held:
            rp = 14 + ((t - p["press"]) * 30) % 26
            d.ellipse(sc(fx - rp, fy - rp, fx + rp, fy + rp), outline=(120, 150, 200), width=S)

    # text field and Run button
    fy = BUTTON[3] + 24
    text(d, (x0 + pad + 2, fy), "or type: open youtube", F("ui", 10.5), (160, 160, 160), "lm")
    d.line(sc(x0 + pad, fy + 11, x1 - 62, fy + 11), fill=(0, 133, 119), width=S)
    rrect(d, (x1 - 54, fy - 13, x1 - pad, fy + 13), 4, fill=(226, 226, 226))
    text(d, (x1 - 33, fy), "Run", F("ui", 11), (30, 30, 30), "mm")

    # log: the newest result on top (the app adds lines at the top)
    ly = fy + 34
    if t >= p["act"] + 0.1:
        k = ease(seg(t, p["act"] + 0.1, p["act"] + 0.45)) * a
        c = mix(WHITE, (0, 0, 0), k)
        mf = F("ui", 10)
        text(d, (x0 + pad, ly), '"%s"' % sc_["said"], mf, c)
        # the call wraps like a TextView: cut where it fits
        call = sc_["call"]
        lines, cur = [], ""
        for ch in call:
            if text_w(cur + ch, mf) > (x1 - x0 - 2 * pad):
                lines.append(cur)
                cur = ""
            cur += ch
        lines.append(cur)
        yy = ly + 15
        for ln in lines:
            text(d, (x0 + pad, yy), ln, mf, c)
            yy += 14
        text(d, (x0 + pad, yy), "-> " + sc_["done"], F("semi", 10), mix(WHITE, (0, 120, 60), k))

    # volume panel on the right edge, the level slides to 40
    if sc_["effect"] == "volume" and t >= p["act"]:
        k = ease(seg(t, p["act"], p["act"] + 0.25)) * a
        lvl = prev_vol + (0.40 - prev_vol) * ease(seg(t, p["act"] + 0.15, p["act"] + 0.75))
        vx0, vx1, vy0, vy1 = x1 - 42, x1 - 12, BUTTON[1] - 4, BUTTON[1] + 196
        rrect(d, (vx0, vy0, vx1, vy1), 15, fill=mix(WHITE, (40, 44, 52), k))
        ty0, ty1 = vy0 + 28, vy1 - 34
        rrect(d, (vx0 + 11, ty0, vx1 - 11, ty1), 4, fill=mix(WHITE, (90, 96, 106), k))
        fyy = ty1 - (ty1 - ty0) * lvl
        rrect(d, (vx0 + 11, fyy, vx1 - 11, ty1), 4, fill=mix(WHITE, (88, 166, 255), k))
        # speaker icon
        sx, sy = (vx0 + vx1) / 2, vy1 - 18
        d.polygon([(v * S) for v in (sx - 6, sy - 3, sx - 2, sy - 3, sx + 3, sy - 7, sx + 3, sy + 7, sx - 2, sy + 3,
                                    sx - 6, sy + 3)], fill=mix(WHITE, (230, 230, 230), k))
        text(d, ((vx0 + vx1) / 2, vy0 + 15), "%d" % round(lvl * 100), F("semi", 10), mix(WHITE, (235, 235, 235), k), "mm")


def under_glow(t, p, sc_, fade):
    """light behind the phone (flashlight), drawn at 1x then blurred"""
    g = Image.new("RGB", (W, H), BG)
    if sc_["effect"] == "torch" and t >= p["act"]:
        k = ease(seg(t, p["act"], p["act"] + 0.35)) * (1 - fade)
        k *= 0.92 + 0.08 * math.sin(t * 5)
        gd = ImageDraw.Draw(g)
        warm = mix(BG, (255, 214, 120), 0.85 * k)
        # halo around the phone and a beam up from the camera corner
        gd.rounded_rectangle((PHONE[0] - 22, PHONE[1] - 22, PHONE[2] + 22, PHONE[3] + 22), radius=44, fill=warm)
        gd.polygon([(60, 60), (140, 60), (360, -60), (-80, -60)], fill=mix(BG, (255, 236, 170), 1.0 * k))
        g = g.filter(ImageFilter.GaussianBlur(18))
    return g


# ---------------------------------------------------------------- header and footer
def draw_header(d):
    text(d, (CARD_X0, 22), "Offline voice agent", F("bold", 19), TEXT, "lm")
    w = text_w("Offline voice agent", F("bold", 19))
    text(d, (CARD_X0 + w + 12, 23), "on a Samsung A21s phone GPU (Mali-G52, one shader core)", F("ui", 12.5),
         DIM, "lm")
    text(d, (CARD_X0, 44), "plain C + Vulkan compute shaders   |   no ML framework   |   no network", F("ui", 11),
         FAINT, "lm")


def draw_footer(d, t, si):
    # one dot per command, the current one lit
    y = 522
    for k in range(len(SCENES)):
        x = CARD_X0 + 6 + k * 16
        d.ellipse(sc(x - 4, y - 4, x + 4, y + 4), fill=TEXT if k == si else FAINT)
    text(d, (CARD_X0 + 6 + len(SCENES) * 16 + 4, y), "speech in, phone action out, everything on the device",
         F("ui", 11), DIM, "lm")
    text(d, (CARD_X1, y), "github.com/BoumedineBillal", F("ui", 11), FAINT, "rm")


# ---------------------------------------------------------------- one frame
def frame(gt):
    si = int(gt // SCENE_LEN) % len(SCENES)
    sc_ = SCENES[si]
    t = gt - si * SCENE_LEN
    p = phases(sc_)
    fade = ease(seg(t, *p["fade"]))
    prev_vol = 0.15

    base = under_glow(t, p, sc_, fade).resize((W * S, H * S), Image.BILINEAR)
    d = ImageDraw.Draw(base)
    glow = Image.new("RGB", (W, H), (0, 0, 0))          # glow on top (cards, packets), blurred

    draw_header(d)
    draw_links(d, glow, t, p)
    for i in range(4):
        draw_card(d, glow, i, t, p, sc_, fade)
    draw_phone(d, t, p, sc_, fade, prev_vol)
    draw_footer(d, t, si)

    img = base.resize((W, H), Image.LANCZOS)
    glow = glow.filter(ImageFilter.GaussianBlur(6))
    return ImageChops.screen(img, glow)


def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    for f in os.listdir(FRAMES_DIR):
        os.remove(os.path.join(FRAMES_DIR, f))
    total = int(SCENE_LEN * len(SCENES) * FPS)
    frames = []
    for n in range(total):
        im = frame(n / FPS)
        im.save(os.path.join(FRAMES_DIR, "f%04d.png" % n))
        frames.append(im)
        if n % 30 == 0:
            print("frame %d / %d" % (n, total))
    ff = shutil.which("ffmpeg")
    if ff:
        pat = os.path.join(FRAMES_DIR, "f%04d.png")
        pal = os.path.join(FRAMES_DIR, "palette.png")
        subprocess.run([ff, "-y", "-v", "error", "-framerate", str(FPS), "-i", pat,
                        "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
        subprocess.run([ff, "-y", "-v", "error", "-framerate", str(FPS), "-i", pat, "-i", pal,
                        "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", OUT_GIF],
                       check=True)
    else:
        frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0,
                       optimize=True)
    print("wrote %s (%.1f MB)" % (OUT_GIF, os.path.getsize(OUT_GIF) / 1e6))


if __name__ == "__main__":
    main()
