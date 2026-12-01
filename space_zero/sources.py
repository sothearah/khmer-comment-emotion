"""Comment sources for Khmer Comment Emotion: pasted text, CSV/Excel files, YouTube links.

YouTube uses the official YouTube Data API v3 (commentThreads.list, 1 quota unit
per page of up to 100 comments). It needs an API key in the environment variable
YOUTUBE_API_KEY (a Space secret). Author names are never collected.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

TEXT_COLUMNS = ("text", "comment", "comments", "content", "message", "review", "body", "feedback")
DATE_COLUMNS = ("date", "time", "datetime", "timestamp", "created", "created_at", "published", "published_at")
LIKE_COLUMNS = ("likes", "like_count", "likecount", "reactions", "upvotes")
YT_API = "https://www.googleapis.com/youtube/v3"


class SourceError(Exception):
    """A user-facing problem with the input (shown in the UI, not a crash)."""


@dataclass
class Comments:
    texts: list[str]
    dates: list[str | None] = field(default_factory=list)  # ISO strings or None
    likes: list[int | None] = field(default_factory=list)
    source: str = ""
    note: str = ""

    def __post_init__(self):
        n = len(self.texts)
        self.dates = self.dates or [None] * n
        self.likes = self.likes or [None] * n


# --------------------------------------------------------------------- paste
def from_paste(block: str, normalize, max_rows: int) -> Comments:
    texts = [normalize(l) for l in (block or "").splitlines()]
    texts = [t for t in texts if t]
    if not texts:
        raise SourceError("Paste at least one comment (one per line).")
    note = f"Analysed the first {max_rows} of {len(texts)} lines." if len(texts) > max_rows else ""
    return Comments(texts[:max_rows], source="Pasted comments", note=note)


# ----------------------------------------------------------------- CSV/Excel
def _pick(columns: list[str], names: tuple[str, ...]) -> str | None:
    low = {c.strip().lower(): c for c in columns if isinstance(c, str)}
    return next((low[n] for n in names if n in low), None)


def from_table(path: str, normalize, max_rows: int) -> Comments:
    import pandas as pd

    if not path:
        raise SourceError("Upload a CSV or Excel file.")
    p = path.lower()
    try:
        if p.endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                raise SourceError("The CSV is not UTF-8. In Excel use 'Save As → CSV UTF-8'.")
    except SourceError:
        raise
    except Exception as e:  # malformed file
        raise SourceError(f"Could not read the file: {e}")
    if df.empty:
        raise SourceError("The file has no rows.")
    cols = [str(c) for c in df.columns]
    df.columns = cols
    text_col = _pick(cols, TEXT_COLUMNS)
    if text_col is None:  # fall back to the column with the longest average text
        obj = [c for c in cols if df[c].dtype == object]
        if not obj:
            raise SourceError("No text column found. Name it 'text' or 'comment'.")
        text_col = max(obj, key=lambda c: df[c].astype(str).str.len().mean())
    date_col, like_col = _pick(cols, DATE_COLUMNS), _pick(cols, LIKE_COLUMNS)

    texts, dates, likes = [], [], []
    parsed_dates = pd.to_datetime(df[date_col], errors="coerce", utc=True) if date_col else None
    for i, raw in enumerate(df[text_col].tolist()):
        t = normalize("" if raw is None or (isinstance(raw, float) and raw != raw) else str(raw))
        if not t:
            continue
        texts.append(t)
        d = parsed_dates.iloc[i] if parsed_dates is not None else None
        dates.append(None if d is None or pd.isna(d) else d.isoformat())
        lk = df[like_col].iloc[i] if like_col else None
        likes.append(int(lk) if lk is not None and str(lk).strip().lstrip("-").isdigit() else None)
    if not texts:
        raise SourceError(f"Column '{text_col}' has no text.")
    total = len(texts)
    note = f"Read column '{text_col}'" + (f", dates from '{date_col}'" if date_col else "") + \
           (f", likes from '{like_col}'" if like_col else "") + "."
    if total > max_rows:
        note += f" Analysed the first {max_rows} of {total} rows."
    return Comments(texts[:max_rows], dates[:max_rows], likes[:max_rows], source=os.path.basename(path), note=note)


# ------------------------------------------------------------------- YouTube
_YT_ID = re.compile(r"(?:v=|/shorts/|/embed/|/live/|youtu\.be/)([A-Za-z0-9_-]{11})")


def youtube_video_id(url: str) -> str | None:
    url = (url or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    m = _YT_ID.search(url)
    return m.group(1) if m else None


def _yt_get(endpoint: str, params: dict) -> dict:
    url = f"{YT_API}/{endpoint}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            reason = json.loads(e.read().decode("utf-8"))["error"]["errors"][0]["reason"]
        except Exception:
            reason = str(e.code)
        messages = {
            "commentsDisabled": "Comments are turned off for this video.",
            "videoNotFound": "Video not found. Check the link.",
            "quotaExceeded": "Today's YouTube API quota is used up. Try again tomorrow.",
            "keyInvalid": "The YouTube API key is invalid.",
            "forbidden": "This video's comments can't be accessed.",
        }
        raise SourceError(messages.get(reason, f"YouTube API error: {reason}"))
    except urllib.error.URLError as e:
        raise SourceError(f"Could not reach YouTube: {e.reason}")


def from_youtube(url: str, normalize, max_rows: int, order: str = "relevance") -> Comments:
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise SourceError("YouTube import is not configured yet (the Space owner needs to add a "
                          "YOUTUBE_API_KEY secret).")
    vid = youtube_video_id(url)
    if not vid:
        low = (url or "").lower()
        other = next((name for key, name in (("facebook.", "Facebook"), ("fb.watch", "Facebook"), ("fb.com", "Facebook"),
                                             ("tiktok.", "TikTok"), ("instagram.", "Instagram"), ("t.me", "Telegram"),
                                             ("x.com", "X"), ("twitter.", "X")) if key in low), None)
        if other:
            raise SourceError(f"Only YouTube links are supported. {other} does not allow apps to read comments from "
                              "a link. Copy the comments into the 'Paste comments' tab (one per line) or upload them "
                              "as a CSV/Excel file instead.")
        if "youtube." in low or "youtu.be" in low:
            raise SourceError("This YouTube link isn't a single video (channel or playlist links don't work). "
                              "Open the video and copy its link, e.g. https://www.youtube.com/watch?v=…")
        raise SourceError("That doesn't look like a YouTube video link. Paste a link like "
                          "https://www.youtube.com/watch?v=… — for other platforms use the 'Paste comments' or "
                          "'CSV / Excel' tab.")
    meta = _yt_get("videos", {"part": "snippet", "id": vid, "key": key}).get("items") or []
    if not meta:
        raise SourceError("Video not found or private.")
    title = meta[0]["snippet"].get("title", vid)
    texts, dates, likes, page = [], [], [], None
    while len(texts) < max_rows:
        params = {"part": "snippet", "videoId": vid, "maxResults": 100, "order": order,
                  "textFormat": "plainText", "key": key}
        if page:
            params["pageToken"] = page
        data = _yt_get("commentThreads", params)
        for item in data.get("items", []):
            s = item["snippet"]["topLevelComment"]["snippet"]
            t = normalize(s.get("textOriginal") or s.get("textDisplay") or "")
            if t:
                texts.append(t)
                dates.append(s.get("publishedAt"))
                likes.append(int(s.get("likeCount", 0)))
        page = data.get("nextPageToken")
        if not page:
            break
    if not texts:
        raise SourceError("This video has no comments yet.")
    texts, dates, likes = texts[:max_rows], dates[:max_rows], likes[:max_rows]
    return Comments(texts, dates, likes, source=f"YouTube: {title}",
                    note=f"Fetched {len(texts)} top-level comments ({order}).")
