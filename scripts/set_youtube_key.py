"""Store your YouTube Data API key as a secret on the Khmer Comment Emotion Space.

Run in YOUR terminal (the key is typed hidden and never printed or saved to disk):
  .venv\\Scripts\\python.exe scripts\\set_youtube_key.py

Uses your existing Hugging Face login (`hf auth login`). The Space restarts
automatically and the "YouTube link" tab starts working.
"""

from __future__ import annotations

import getpass
import json
import sys
import urllib.error
import urllib.request

from huggingface_hub import HfApi

SPACE = "sothearah/khmer-comment-emotion"


def check_key(key: str) -> str | None:
    """Return an error message if the key does not work for the YouTube Data API."""
    url = ("https://www.googleapis.com/youtube/v3/videos?part=id&id=dQw4w9WgXcQ&key="
           + urllib.request.quote(key, safe=""))
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            json.loads(r.read())
        return None
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())["error"]["message"]
        except Exception:
            return f"HTTP {e.code}"
    except urllib.error.URLError as e:
        return f"network error: {e.reason}"


def main() -> None:
    key = getpass.getpass("Paste your YouTube Data API key (input hidden): ").strip()
    if not key:
        sys.exit("No key entered.")
    print("Checking the key with YouTube...")
    err = check_key(key)
    if err:
        sys.exit(f"The key did not work: {err}\n"
                 "Make sure 'YouTube Data API v3' is ENABLED for the same Google Cloud project.")
    HfApi().add_space_secret(SPACE, "YOUTUBE_API_KEY", key,
                             description="YouTube Data API v3 key for the YouTube link tab")
    print(f"Done: secret YOUTUBE_API_KEY saved on {SPACE}. The Space is restarting (about 1-2 minutes).")


if __name__ == "__main__":
    main()
