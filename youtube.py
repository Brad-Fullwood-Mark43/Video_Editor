"""YouTube transcripts: paste links, get clean transcripts to download.

Order of attempts for each video:
  1. YouTube's own captions (manual first, then auto-generated) via youtube-transcript-api
  2. If there are no captions (or the caption request is blocked), download the audio
     with yt-dlp and transcribe it with the same Whisper model the video tool uses.

YouTube often blocks requests from cloud servers. If that happens, set YT_PROXY
(e.g. http://user:pass@host:port, a residential proxy works best) and optionally
YT_COOKIES (the contents of a cookies.txt export) on the server.
"""
import json
import os
import queue
import re
import threading
import time
from urllib.parse import parse_qs, urlparse

from flask import Response, abort, jsonify, render_template, request

ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
NOISE_RE = re.compile(r"\[(music|applause|laughter|__)\]|♪+", re.I)


def parse_link(text):
    """Return ("video", id), ("playlist", url) or None for one pasted line."""
    text = text.strip()
    if not text:
        return None
    if ID_RE.match(text):
        return ("video", text)
    if not text.startswith("http"):
        text = "https://" + text
    u = urlparse(text)
    host = (u.hostname or "").lower().replace("www.", "").replace("m.", "")
    q = parse_qs(u.query)
    vid = None
    if host == "youtu.be":
        vid = u.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        if "v" in q:
            vid = q["v"][0]
        else:
            m = re.match(r"^/(shorts|live|embed|v)/([^/?#]+)", u.path)
            if m:
                vid = m.group(2)
        if not vid and "list" in q:
            return ("playlist", "https://www.youtube.com/playlist?list=" + q["list"][0])
    if vid and ID_RE.match(vid):
        return ("video", vid)
    return None


def fmt_ts(t):
    t = int(t)
    h, m, s = t // 3600, (t % 3600) // 60, t % 60
    return "%d:%02d:%02d" % (h, m, s) if h else "%d:%02d" % (m, s)


def paragraphs(segments, soft=40.0, hard=75.0, gap=2.5):
    """Group short caption snippets into readable paragraphs: (start, text).
    Break at a sentence end after `soft` seconds or after a pause, always by `hard`."""
    out, cur, start, last_end = [], [], None, None
    for seg in segments:
        text = NOISE_RE.sub("", seg["text"].replace("\n", " ")).strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        s = seg["s"]
        if cur:
            sentence_end = cur[-1][-1:] in ".?!"
            paused = last_end is not None and s - last_end > gap
            if s - start >= hard or (sentence_end and (s - start >= soft or paused)):
                out.append((start, " ".join(cur)))
                cur = []
        if not cur:
            start = s
        cur.append(text)
        last_end = s + seg.get("d", 0)
    if cur:
        out.append((start, " ".join(cur)))
    return out


def to_markdown(rec, timestamps=True):
    lines = ["# " + (rec.get("title") or rec["id"]), ""]
    if rec.get("channel"):
        lines.append("- Channel: " + rec["channel"])
    lines.append("- URL: https://www.youtube.com/watch?v=" + rec["id"])
    src = {"captions": "YouTube captions", "auto-captions": "YouTube auto-generated captions",
           "whisper": "Whisper speech-to-text"}.get(rec.get("source"), rec.get("source", ""))
    if src:
        lines.append("- Transcript source: " + src)
    lines.append("")
    for start, text in paragraphs(rec.get("segments", [])):
        lines.append(("[%s] " % fmt_ts(start) if timestamps else "") + text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def to_text(rec, timestamps=False):
    head = (rec.get("title") or rec["id"]) + "\nhttps://www.youtube.com/watch?v=" + rec["id"] + "\n\n"
    body = "\n\n".join(("[%s] " % fmt_ts(s) if timestamps else "") + t
                       for s, t in paragraphs(rec.get("segments", [])))
    return head + body + "\n"


def safe_filename(s):
    s = re.sub(r"[^\w\- ]+", "", s or "").strip().replace(" ", "_")
    return (s[:80] or "transcript")


class YouTube:
    def __init__(self, data_dir, get_model, ffmpeg_exe):
        self.dir = os.path.join(data_dir, "youtube")
        self.tmp = os.path.join(self.dir, "tmp")
        os.makedirs(self.tmp, exist_ok=True)
        self.get_model = get_model
        self.ffmpeg_exe = ffmpeg_exe
        self.proxy = os.environ.get("YT_PROXY", "").strip() or None
        self.cookiefile = None
        cookies = os.environ.get("YT_COOKIES", "").strip()
        if cookies:
            self.cookiefile = os.path.join(self.dir, "cookies.txt")
            with open(self.cookiefile, "w") as f:
                f.write(cookies + "\n")
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.live = {}   # id -> {"state","progress","msg"} for in-flight work
        threading.Thread(target=self._worker, daemon=True).start()
        # Anything left unfinished by a restart gets picked back up.
        for rec in self.all():
            if rec.get("state") in ("queued", "working"):
                self.q.put(("video", rec["id"], rec.get("model", "small.en")))

    # ---------- storage
    def path(self, vid):
        return os.path.join(self.dir, vid + ".json")

    def load(self, vid):
        try:
            with open(self.path(vid)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def save(self, rec):
        tmp = self.path(rec["id"]) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, self.path(rec["id"]))

    def all(self):
        recs = []
        for f in os.listdir(self.dir):
            if f.endswith(".json"):
                r = self.load(f[:-5])
                if r:
                    recs.append(r)
        return sorted(recs, key=lambda r: r.get("added", 0), reverse=True)

    def update(self, vid, **kw):
        rec = self.load(vid) or {"id": vid}
        rec.update(kw)
        self.save(rec)
        return rec

    def set_live(self, vid, **kw):
        with self.lock:
            self.live.setdefault(vid, {}).update(kw)

    # ---------- queueing
    def add(self, text, model):
        added, bad = [], []
        for line in re.split(r"[\s,]+", text or ""):
            if not line.strip():
                continue
            p = parse_link(line)
            if not p:
                bad.append(line)
                continue
            kind, val = p
            if kind == "video":
                if self.enqueue(val, model):
                    added.append(val)
            else:
                self.q.put(("playlist", val, model))
                added.append(val)
        return added, bad

    def enqueue(self, vid, model, force=False):
        rec = self.load(vid)
        if rec and rec.get("state") in ("ready", "queued", "working") and not force:
            return False
        self.update(vid, state="queued", error="", model=model,
                    added=(rec or {}).get("added") or time.time())
        self.set_live(vid, state="queued", progress=0, msg="")
        self.q.put(("video", vid, model))
        return True

    def _worker(self):
        while True:
            kind, val, model = self.q.get()
            try:
                if kind == "playlist":
                    for vid in self.expand_playlist(val):
                        self.enqueue(vid, model)
                else:
                    self.process(val, model)
            except Exception as e:
                if kind == "video":
                    self.update(val, state="error", error=friendly(e))
                    self.set_live(val, state="error")
            finally:
                if kind == "video":
                    with self.lock:
                        self.live.pop(val, None)
            self.q.task_done()

    # ---------- network helpers
    def ydl_opts(self, **extra):
        opts = {"quiet": True, "no_warnings": True, "noprogress": True,
                "ffmpeg_location": self.ffmpeg_exe()}
        if self.proxy:
            opts["proxy"] = self.proxy
        if self.cookiefile:
            opts["cookiefile"] = self.cookiefile
        opts.update(extra)
        return opts

    def expand_playlist(self, url):
        import yt_dlp
        with yt_dlp.YoutubeDL(self.ydl_opts(extract_flat=True)) as ydl:
            info = ydl.extract_info(url, download=False)
        return [e["id"] for e in info.get("entries") or [] if e and ID_RE.match(e.get("id", ""))]

    def metadata(self, vid):
        import requests
        try:
            r = requests.get("https://www.youtube.com/oembed",
                             params={"url": "https://www.youtube.com/watch?v=" + vid, "format": "json"},
                             proxies={"http": self.proxy, "https": self.proxy} if self.proxy else None,
                             timeout=15)
            if r.ok:
                j = r.json()
                return j.get("title"), j.get("author_name")
        except Exception:
            pass
        return None, None

    # ---------- the actual work
    def process(self, vid, model):
        self.update(vid, state="working", error="")
        self.set_live(vid, state="working", progress=0, msg="Looking up video")
        title, channel = self.metadata(vid)
        self.update(vid, title=title, channel=channel)

        self.set_live(vid, msg="Fetching captions")
        caption_err = None
        try:
            segments, source, lang = self.captions(vid)
        except Exception as e:
            caption_err = e
            segments = None
        if not segments:
            self.set_live(vid, msg="No usable captions, transcribing the audio")
            try:
                segments, lang = self.whisper(vid, model)
                source = "whisper"
            except Exception as e:
                raise RuntimeError(friendly(e, caption_err))
        words = sum(len(s["text"].split()) for s in segments)
        self.update(vid, state="ready", segments=segments, source=source, language=lang,
                    words=words, finished=time.time(), error="")

    def captions(self, vid):
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api.proxies import GenericProxyConfig
        api = YouTubeTranscriptApi(
            proxy_config=GenericProxyConfig(http_url=self.proxy, https_url=self.proxy)
            if self.proxy else None)
        tl = api.list(vid)
        tr = None
        try:
            tr = tl.find_transcript(["en", "en-US", "en-GB", "en-CA", "en-AU"])
        except Exception:
            for t in tl:
                tr = t.translate("en") if t.is_translatable and not t.language_code.startswith("en") else t
                break
        if tr is None:
            return None, None, None
        fetched = tr.fetch()
        segs = [{"s": round(x.start, 2), "d": round(x.duration, 2), "text": x.text} for x in fetched]
        source = "auto-captions" if tr.is_generated else "captions"
        return segs, source, tr.language_code

    def whisper(self, vid, model):
        import yt_dlp
        out = os.path.join(self.tmp, vid + ".%(ext)s")
        info_box = {}

        def hook(d):
            if d.get("status") == "downloading" and d.get("total_bytes"):
                pct = int(d["downloaded_bytes"] / d["total_bytes"] * 100)
                self.set_live(vid, msg="Downloading audio %d%%" % pct)

        opts = self.ydl_opts(format="bestaudio[ext=m4a]/bestaudio/best", outtmpl=out,
                             progress_hooks=[hook])
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info("https://www.youtube.com/watch?v=" + vid, download=True)
            path = ydl.prepare_filename(info)
            info_box.update(info)
        rec = self.load(vid) or {}
        if not rec.get("title"):
            self.update(vid, title=info_box.get("title"), channel=info_box.get("uploader"))
        try:
            self.set_live(vid, msg="Loading %s model" % model)
            m = self.get_model(model)
            self.set_live(vid, msg="Transcribing audio")
            segments, info = m.transcribe(path, language="en", vad_filter=True,
                                          condition_on_previous_text=False)
            total = info.duration or 1
            segs = []
            for s in segments:
                segs.append({"s": round(s.start, 2), "d": round(s.end - s.start, 2), "text": s.text.strip()})
                self.set_live(vid, progress=min(99, int(s.end / total * 100)),
                              msg="Transcribing audio %d%%" % min(99, int(s.end / total * 100)))
            return segs, "en"
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    # ---------- views
    def status_rows(self):
        rows = []
        with self.lock:
            live = {k: dict(v) for k, v in self.live.items()}
        for r in self.all():
            lv = live.get(r["id"], {})
            rows.append({"id": r["id"], "title": r.get("title"), "channel": r.get("channel"),
                         "state": r.get("state"), "error": r.get("error", ""),
                         "source": r.get("source"), "words": r.get("words"),
                         "msg": lv.get("msg", ""), "progress": lv.get("progress", 0)})
        return rows


def friendly(e, caption_err=None):
    name = type(e).__name__
    msg = str(e)
    blocked = any(k in (name + msg + type(caption_err).__name__ + str(caption_err or ""))
                  for k in ("IpBlocked", "RequestBlocked", "Sign in to confirm", "429", "bot"))
    if blocked:
        return ("YouTube is blocking requests from this server. Set a YT_PROXY variable on "
                "Railway (a residential proxy) and retry.")
    if "Private video" in msg or "VideoUnavailable" in name or "unavailable" in msg.lower():
        return "Video is private or unavailable."
    first = msg.strip().splitlines()[0] if msg.strip() else name
    return first[:300]


def register(app, data_dir, get_model, ffmpeg_exe):
    yt = YouTube(data_dir, get_model, ffmpeg_exe)

    def need(vid):
        if not ID_RE.match(vid):
            abort(404)
        rec = yt.load(vid)
        if not rec:
            abort(404)
        return rec

    def download(body, filename, mime):
        return Response(body, mimetype=mime + "; charset=utf-8", headers={
            "Content-Disposition": 'attachment; filename="%s"' % filename})

    @app.route("/youtube")
    def youtube_page():
        return render_template("youtube.html", proxy=bool(yt.proxy))

    @app.route("/api/yt/add", methods=["POST"])
    def yt_add():
        body = request.get_json(force=True)
        model = body.get("model", "small.en")
        if model not in ("base.en", "small.en", "medium.en"):
            model = "small.en"
        added, bad = yt.add(body.get("urls", ""), model)
        return jsonify(added=added, bad=bad)

    @app.route("/api/yt/list")
    def yt_list():
        return jsonify(yt.status_rows())

    @app.route("/api/yt/retry/<vid>", methods=["POST"])
    def yt_retry(vid):
        rec = need(vid)
        yt.enqueue(vid, rec.get("model", "small.en"), force=True)
        return jsonify(ok=True)

    @app.route("/api/yt/delete/<vid>", methods=["POST"])
    def yt_delete(vid):
        need(vid)
        try:
            os.remove(yt.path(vid))
        except OSError:
            pass
        return jsonify(ok=True)

    @app.route("/yt/<vid>.md")
    def yt_md(vid):
        rec = need(vid)
        body = to_markdown(rec, timestamps=request.args.get("ts", "1") != "0")
        if request.args.get("view"):
            return Response(body, mimetype="text/plain; charset=utf-8")
        return download(body, safe_filename(rec.get("title")) + ".md", "text/markdown")

    @app.route("/yt/<vid>.txt")
    def yt_txt(vid):
        rec = need(vid)
        return download(to_text(rec, timestamps=request.args.get("ts") == "1"),
                        safe_filename(rec.get("title")) + ".txt", "text/plain")

    @app.route("/yt/combined.md")
    def yt_combined():
        ids = [i for i in request.args.get("ids", "").split(",") if ID_RE.match(i)]
        recs = [yt.load(i) for i in ids] if ids else yt.all()
        recs = [r for r in recs if r and r.get("state") == "ready"]
        if not recs:
            abort(404)
        ts = request.args.get("ts", "1") != "0"
        parts = ["# YouTube transcripts (%d videos)\n" % len(recs)]
        parts += [to_markdown(r, timestamps=ts) for r in recs]
        stamp = time.strftime("%Y-%m-%d")
        return download("\n---\n\n".join(parts), "youtube_transcripts_%s.md" % stamp, "text/markdown")

    return yt
