"""Duck Bleeper - transcribe videos, review swear words, and mute or bleep them.

Run with ./start.command (or: python3 app.py) and open http://127.0.0.1:5055
"""
import hashlib
import hmac
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from datetime import timedelta

from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   send_file, session, url_for)
from werkzeug.utils import secure_filename

BASE = os.path.dirname(os.path.abspath(__file__))
# On Railway, set DATA_DIR to the volume mount (e.g. /data) so files survive redeploys.
DATA = os.environ.get("DATA_DIR") or os.environ.get("RAILWAY_VOLUME_MOUNT_PATH") or BASE
VIDEOS = os.path.join(DATA, "videos")
WORK = os.path.join(DATA, "work")
OUTPUT = os.path.join(DATA, "output")
UPLOADS = os.path.join(DATA, "uploads")   # partial uploads in progress
_custom_words = os.path.join(DATA, "words.txt")
WORDS_FILE = _custom_words if os.path.exists(_custom_words) else os.path.join(BASE, "words.txt")
VIDEO_EXTS = (".mov", ".mp4", ".m4v")
PORT = int(os.environ.get("PORT", "5055"))
PASSWORD = os.environ.get("APP_PASSWORD", "")
HOSTED = bool(os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("HOSTED"))

# A light hint so Whisper writes swear words out instead of "f***" or skipping them.
PROMPT = "Hunters talking in a duck blind. Verbatim transcript, including swearing."

for d in (VIDEOS, WORK, OUTPUT, UPLOADS):
    os.makedirs(d, exist_ok=True)
# Keep downloaded speech models on the volume so they download only once.
os.environ.setdefault("HF_HOME", os.path.join(DATA, "models"))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or hashlib.sha256(
    ("duck-bleeper:" + PASSWORD).encode()).hexdigest()
app.permanent_session_lifetime = timedelta(days=60)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = HOSTED


@app.before_request
def require_login():
    if not PASSWORD or request.endpoint in ("login", "static", "health"):
        return None
    if session.get("ok"):
        return None
    if request.path.startswith("/api/"):
        return jsonify(error="login required"), 401
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        if hmac.compare_digest(request.form.get("password", ""), PASSWORD):
            session.permanent = True
            session["ok"] = True
            return redirect(url_for("index"))
        time.sleep(1)
        error = "Wrong password"
    return render_template("login.html", error=error)


@app.route("/health")
def health():
    return "ok"
jobs = {}            # video name -> {"state", "progress", "msg"}
jobs_lock = threading.Lock()
transcribe_q = queue.Queue()
_models = {}


# ---------------------------------------------------------------- helpers

def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def list_videos():
    return sorted(
        f for f in os.listdir(VIDEOS)
        if f.lower().endswith(VIDEO_EXTS) and not f.startswith(".")
    )


def check_name(name):
    if name not in list_videos():
        abort(404)
    return name


def stem(name):
    return os.path.splitext(name)[0]


def work_path(name):
    return os.path.join(WORK, stem(name) + ".json")


def output_name(name):
    return stem(name) + "_clean.mov"


def load_data(name):
    p = work_path(name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save_data(name, data):
    tmp = work_path(name) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, work_path(name))


def set_job(name, **kw):
    with jobs_lock:
        jobs.setdefault(name, {}).update(kw)


def probe(path):
    """Return (duration_seconds, audio_index, sample_rate) using ffmpeg -i output."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                       capture_output=True, text=True)
    txt = r.stderr
    dur = 0.0
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    audio_idx, sr, n = None, 48000, 0
    for line in txt.splitlines():
        if "Stream #" in line and "Audio:" in line:
            codec = line.split("Audio:")[1].strip().split()[0].strip(",").lower()
            # Newer iPhones add a spatial-audio (apac) track ffmpeg can't decode; skip it.
            if audio_idx is None and codec not in ("apac", "none", "unknown"):
                audio_idx = n
                ms = re.search(r"(\d+) Hz", line)
                if ms:
                    sr = int(ms.group(1))
            n += 1
    return dur, audio_idx, sr


# ---------------------------------------------------------------- swear list

def load_wordlist():
    exact, anywhere = set(), set()
    if os.path.exists(WORDS_FILE):
        with open(WORDS_FILE) as f:
            for line in f:
                line = line.strip().lower()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("*"):
                    anywhere.add(line[1:])
                else:
                    exact.add(line)
    return exact, anywhere


def norm(word):
    return re.sub(r"[^a-z*']", "", word.lower()).strip("'")


def is_swear(word, exact, anywhere):
    w = norm(word)
    if not w:
        return False
    if "*" in w and len(w) > 1:          # Whisper sometimes writes "f***"
        return True
    base = w.replace("'", "")
    if base in exact:
        return True
    for suffix in ("s", "es", "ed", "ing", "in", "er", "ers"):
        if base.endswith(suffix) and base[: -len(suffix)] in exact:
            return True
    return any(a in base for a in anywhere)


# ---------------------------------------------------------------- transcription

_models_lock = threading.Lock()


def get_model(size):
    with _models_lock:   # the video tool and the YouTube tool share models
        if size not in _models:
            from faster_whisper import WhisperModel
            threads = int(os.environ.get("WHISPER_THREADS", "0"))  # 0 = library default
            _models[size] = WhisperModel(size, device="cpu", compute_type="int8",
                                         cpu_threads=threads)
        return _models[size]


def transcribe(name, size):
    src = os.path.join(VIDEOS, name)
    wav = os.path.join(WORK, stem(name) + ".wav")
    set_job(name, state="transcribing", progress=0, msg="Extracting audio")
    dur, aidx, _ = probe(src)
    if aidx is None:
        raise RuntimeError("No usable audio track found")
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
                    "-i", src, "-map", "0:a:%d" % aidx, "-ac", "1", "-ar", "16000", wav],
                   check=True)
    set_job(name, msg="Loading %s model (first time downloads it)" % size)
    model = get_model(size)
    set_job(name, msg="Transcribing")
    segments, info = model.transcribe(
        wav, language="en", word_timestamps=True, vad_filter=False,
        initial_prompt=PROMPT, condition_on_previous_text=False)
    total = info.duration or dur or 1
    exact, anywhere = load_wordlist()
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"i": len(words), "w": w.word.strip(),
                          "s": round(w.start, 3), "e": round(w.end, 3),
                          "p": round(w.probability, 3)})
        set_job(name, progress=min(99, int(seg.end / total * 100)))
    flagged = [w["i"] for w in words if is_swear(w["w"], exact, anywhere)]
    old = load_data(name) or {}
    save_data(name, {
        "video": name, "duration": dur, "model": size, "audio_index": aidx,
        "words": words, "flagged": flagged, "marked": flagged,
        "manual": old.get("manual", []),
        "mode": old.get("mode", "bleep"), "pad": old.get("pad", 0.12),
        "transcribed_at": time.time(),
    })
    try:
        os.remove(wav)
    except OSError:
        pass
    set_job(name, state="ready", progress=100, msg="")


def worker():
    while True:
        name, size = transcribe_q.get()
        try:
            transcribe(name, size)
        except Exception as e:  # keep the worker alive
            set_job(name, state="error", msg=str(e))
        transcribe_q.task_done()


threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------- rendering

def censor_ranges(data):
    pad = float(data.get("pad", 0.12))
    dur = data.get("duration") or 1e9
    rng = []
    words = data["words"]
    for i in data.get("marked", []):
        if 0 <= i < len(words):
            rng.append([words[i]["s"] - pad, words[i]["e"] + pad])
    for s, e in data.get("manual", []):
        rng.append([float(s), float(e)])
    rng = sorted([max(0, a), min(dur, b)] for a, b in rng if b > a)
    merged = []
    for a, b in rng:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def render(name):
    data = load_data(name)
    src = os.path.join(VIDEOS, name)
    out = os.path.join(OUTPUT, output_name(name))
    tmp = out + ".part.mov"
    _, aidx, sr = probe(src)
    ranges = censor_ranges(data)
    set_job(name, state="rendering", msg="Rendering %d spot(s)" % len(ranges))
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", src]
    if ranges:
        expr = "+".join("between(t,%.3f,%.3f)" % (a, b) for a, b in ranges)
        if data.get("mode") == "mute":
            fc = "[0:a:%d]volume='if(%s,0,1)':eval=frame[aout]" % (aidx, expr)
        else:
            fc = ("[0:a:%d]volume='if(%s,0,1)':eval=frame[a0];"
                  "sine=frequency=1000:sample_rate=%d,volume='if(%s,0.3,0)':eval=frame[b];"
                  "[a0][b]amix=inputs=2:duration=first:normalize=0[aout]"
                  % (aidx, expr, sr, expr))
        cmd += ["-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]",
                "-c:a", "aac", "-b:a", "256k"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a:%d" % aidx, "-c:a", "copy"]
    cmd += ["-c:v", "copy", "-map_metadata", "0",
            "-movflags", "+faststart+use_metadata_tags", "-f", "mov", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-600:])
    os.replace(tmp, out)
    data["rendered_at"] = time.time()
    save_data(name, data)
    set_job(name, state="rendered", msg="")


def render_async(name):
    def run():
        try:
            render(name)
        except Exception as e:
            set_job(name, state="error", msg=str(e))
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- routes

@app.route("/")
def index():
    return render_template("index.html", videos_dir=VIDEOS, output_dir=OUTPUT,
                           hosted=HOSTED, login=bool(PASSWORD))


@app.route("/review/<path:name>")
def review(name):
    check_name(name)
    if not load_data(name):
        abort(404)
    return render_template("review.html", name=name, output_dir=OUTPUT, hosted=HOSTED)


@app.route("/video/<path:name>")
def video(name):
    check_name(name)
    return send_file(os.path.join(VIDEOS, name), conditional=True)


@app.route("/out/<path:name>")
def out_video(name):
    check_name(name)
    p = os.path.join(OUTPUT, output_name(name))
    if not os.path.exists(p):
        abort(404)
    if request.args.get("dl"):
        return send_file(p, conditional=True, as_attachment=True,
                         download_name=output_name(name))
    return send_file(p, conditional=True)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Chunked upload: the browser sends the file in pieces so big iPhone videos
    don't hit request size or time limits. Each piece says where it starts."""
    name = secure_filename(request.args.get("name", ""))
    if not name or not name.lower().endswith(VIDEO_EXTS):
        return jsonify(error="Only .mov, .mp4 or .m4v files"), 400
    try:
        offset = int(request.args["offset"])
        total = int(request.args["total"])
    except (KeyError, ValueError):
        abort(400)
    part = os.path.join(UPLOADS, name + ".part")
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if offset == 0 and have:
        os.remove(part)
        have = 0
    if offset != have:                       # out of sync: tell the browser where to resume
        return jsonify(error="offset", have=have), 409
    with open(part, "ab") as f:
        shutil.copyfileobj(request.stream, f, 1024 * 1024)
    have = os.path.getsize(part)
    if have >= total:
        dest = os.path.join(VIDEOS, name)
        base, ext = os.path.splitext(name)
        n = 2
        while os.path.exists(dest):
            dest = os.path.join(VIDEOS, "%s_%d%s" % (base, n, ext))
            n += 1
        os.replace(part, dest)
        return jsonify(ok=True, done=True, name=os.path.basename(dest))
    return jsonify(ok=True, have=have)


@app.route("/api/delete/<path:name>", methods=["POST"])
def api_delete(name):
    check_name(name)
    with jobs_lock:
        if jobs.get(name, {}).get("state") in ("queued", "transcribing", "rendering"):
            return jsonify(error="busy"), 409
        jobs.pop(name, None)
    for p in (os.path.join(VIDEOS, name), work_path(name),
              os.path.join(OUTPUT, output_name(name))):
        if os.path.exists(p):
            os.remove(p)
    return jsonify(ok=True)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/api/status")
def status():
    rows = []
    for v in list_videos():
        d = load_data(v)
        with jobs_lock:
            j = dict(jobs.get(v, {}))
        state = j.get("state")
        if state in (None, "ready", "rendered"):
            if d is None:
                state = "new"
            elif os.path.exists(os.path.join(OUTPUT, output_name(v))) and \
                    d.get("rendered_at", 0) >= d.get("transcribed_at", 0):
                state = "rendered"
            else:
                state = "ready"
        rows.append({
            "name": v, "state": state, "progress": j.get("progress", 0),
            "msg": j.get("msg", ""),
            "flagged": len(d["flagged"]) if d else None,
            "marked": (len(d.get("marked", [])) + len(d.get("manual", []))) if d else None,
            "model": d.get("model") if d else None,
        })
    return jsonify(rows)


@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    body = request.get_json(force=True)
    size = body.get("model", "small.en")
    if size not in ("tiny.en", "base.en", "small.en", "medium.en", "large-v3"):
        abort(400)
    names = body.get("names") or []
    for n in names:
        check_name(n)
        with jobs_lock:
            if jobs.get(n, {}).get("state") in ("queued", "transcribing"):
                continue
        set_job(n, state="queued", progress=0, msg="Waiting")
        transcribe_q.put((n, size))
    return jsonify(ok=True)


@app.route("/api/data/<path:name>")
def api_data(name):
    check_name(name)
    d = load_data(name)
    if not d:
        abort(404)
    return jsonify(d)


@app.route("/api/save/<path:name>", methods=["POST"])
def api_save(name):
    check_name(name)
    d = load_data(name)
    body = request.get_json(force=True)
    d["marked"] = sorted(set(int(i) for i in body.get("marked", [])))
    d["manual"] = [[round(float(s), 3), round(float(e), 3)]
                   for s, e in body.get("manual", []) if float(e) > float(s)]
    d["mode"] = "mute" if body.get("mode") == "mute" else "bleep"
    d["pad"] = max(0.0, min(1.0, float(body.get("pad", 0.12))))
    d["edited_at"] = time.time()
    d["rendered_at"] = 0
    save_data(name, d)
    return jsonify(ok=True, ranges=censor_ranges(d))


@app.route("/api/render/<path:name>", methods=["POST"])
def api_render(name):
    check_name(name)
    if not load_data(name):
        abort(400)
    set_job(name, state="rendering", msg="Starting")
    render_async(name)
    return jsonify(ok=True)


@app.route("/api/job/<path:name>")
def api_job(name):
    check_name(name)
    with jobs_lock:
        return jsonify(jobs.get(name, {}))


import youtube  # noqa: E402  (YouTube transcript tool; registers its own routes)

yt_tool = youtube.register(app, DATA, lambda size: get_model(size), ffmpeg_exe)


if __name__ == "__main__":
    if HOSTED:
        # Started without gunicorn on a server: listen on all interfaces so the proxy can reach us.
        print("Duck Bleeper listening on 0.0.0.0:%d, data in %s" % (PORT, DATA))
        app.run(host="0.0.0.0", port=PORT, threaded=True)
    else:
        if not os.environ.get("NO_BROWSER"):
            threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:%d" % PORT)).start()
        print("\n  Duck Bleeper running at http://127.0.0.1:%d  (Ctrl+C to quit)\n" % PORT)
        app.run(host="127.0.0.1", port=PORT, threaded=True)
