"""Independent Civitai preview downloader patch for Wan2GP LoRA Organizer.

Does not modify plugin.py. Uses Civitai's public API and an optional Bearer
token.

What it does
------------
* Settings: API key + download options are injected into the existing
  "Settings" accordion.
* Group action row: "Check Previews" and "Download Missing" buttons.
* Flow for every LoRA:
    1. modelId from LoRA Manager metadata;
    2. if there is none -> SHA256 of the file (cached on disk) -> Civitai
       by-hash lookup;
    3. if previews (image / mp4 / optional gallery) already exist -> skipped,
       otherwise only the missing ones are downloaded.
* Thumbnails: when more than one media item is cached for a LoRA, the
  thumbnail gets  < >  arrows (images and videos) - in the LoRA list itself,
  not in the metadata panel.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_ROOT = "https://civitai.com/api/v1"
VERSION = "1.3"
USER_AGENT = "Wan2GP-LoRA-Organizer-CivitaiPreview/" + VERSION
MAX_IMAGE_BYTES = 35 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
NEGATIVE_TTL = 7 * 24 * 3600          # "not on Civitai" answers are re-checked after 7 days
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

_STATE_DIR = Path.home() / ".wan2gp"
_UI_CONFIG_PATH = _STATE_DIR / "civitai_preview_settings.json"
_HASH_LOOKUP_PATH = _STATE_DIR / "civitai_hash_lookup.json"
_NEGATIVE_PATH = _STATE_DIR / "civitai_unavailable.json"

_CHECK_LOCK = threading.RLock()
_FILE_LOCK = threading.RLock()
_CHECKED: dict[str, tuple[float, str]] = {}
_JSON_CACHE: dict[str, tuple[int, object]] = {}
_PATCHED = False
_PLUGIN_MODULE = None


# --------------------------------------------------------------------------
# small JSON helpers (cached by mtime so list rendering stays cheap)
# --------------------------------------------------------------------------
def _load_json(path: Path, default):
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return default
    key = str(path)
    with _FILE_LOCK:
        cached = _JSON_CACHE.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default
    with _FILE_LOCK:
        _JSON_CACHE[key] = (mtime, data)
    return data


def _save_json(path: Path, data) -> None:
    try:
        with _FILE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            _JSON_CACHE.pop(str(path), None)
    except Exception:
        pass


# --------------------------------------------------------------------------
# settings / key
# --------------------------------------------------------------------------
_BOOL_KEYS = ("auto_download", "download_images", "download_videos", "download_gallery")


def _read_ui_settings() -> dict:
    settings = {
        "auto_download": True, "download_images": True, "download_videos": True,
        "download_gallery": False, "gallery_limit": 12, "extra_preview_dirs": [],
    }
    data = _load_json(_UI_CONFIG_PATH, {})
    if isinstance(data, dict):
        for key in _BOOL_KEYS:
            if key in data:
                settings[key] = bool(data[key])
        try:
            settings["gallery_limit"] = max(1, min(100, int(data.get("gallery_limit", 12))))
        except Exception:
            pass
        extra = data.get("extra_preview_dirs", [])
        if isinstance(extra, str):
            extra = extra.splitlines()
        if isinstance(extra, list):
            settings["extra_preview_dirs"] = [os.path.normpath(str(x).strip().strip('"'))
                                              for x in extra if str(x).strip()]
    return settings


def _save_preferences_cb(auto_download, download_images, download_videos, download_gallery, gallery_limit,
                         extra_dirs=""):
    try:
        limit = max(1, min(100, int(gallery_limit or 12)))
    except Exception:
        limit = 12
    try:
        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        _UI_CONFIG_PATH.write_text(json.dumps({
            "auto_download": bool(auto_download),
            "download_images": bool(download_images),
            "download_videos": bool(download_videos),
            "download_gallery": bool(download_gallery),
            "gallery_limit": limit,
            "extra_preview_dirs": [l.strip().strip('"') for l in str(extra_dirs or "").splitlines() if l.strip()],
        }, indent=2), encoding="utf-8")
        _JSON_CACHE.pop(str(_UI_CONFIG_PATH), None)
        return "Download settings saved."
    except Exception as exc:
        return "Could not save download settings: " + _short_error(exc)


def _key_path() -> Path:
    # Deliberately outside the Wan2GP repository: the API key must never be
    # included in a fork commit or plugin data/settings JSON.
    return _STATE_DIR / "civitai_api_key.txt"


def _read_key() -> str:
    try:
        return _key_path().read_text(encoding="utf-8").strip()
    except OSError:
        return os.environ.get("CIVITAI_API_KEY", "").strip()


def _write_key(value: str) -> str:
    path = _key_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = (value or "").strip()
    if value:
        path.write_text(value, encoding="utf-8")
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    return "API key saved locally." if value else "Saved API key cleared. Public API access will be used where available."


def _short_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 401:
            return "Civitai rejected the API key (HTTP 401). Check the key."
        if exc.code == 429:
            return "Civitai rate limit reached (HTTP 429); try again later."
        return f"Civitai HTTP {exc.code}."
    if isinstance(exc, urllib.error.URLError):
        return "Network error connecting to Civitai."
    return str(exc)[:180] or exc.__class__.__name__


def _save_key_cb(value):
    try:
        return _write_key(value)
    except Exception as exc:
        return "Could not save API key: " + _short_error(exc)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _request(url: str, token: str = "", timeout: int = 18, max_bytes: int | None = None):
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json, */*"}
    if token:
        headers["Authorization"] = "Bearer " + token
    for attempt in range(2):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                content_length = response.headers.get("Content-Length")
                if max_bytes is not None and content_length and int(content_length) > max_bytes:
                    raise ValueError(f"Media exceeds the {max_bytes // (1024 * 1024)} MB safety limit")
                data = response.read((max_bytes + 1) if max_bytes is not None else -1)
                if max_bytes is not None and len(data) > max_bytes:
                    raise ValueError(f"Media exceeds the {max_bytes // (1024 * 1024)} MB safety limit")
                return data, response.headers.get_content_type(), response.geturl()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:      # one polite retry
                try:
                    wait = min(20.0, float(exc.headers.get("Retry-After", "3")))
                except Exception:
                    wait = 3.0
                time.sleep(wait)
                continue
            raise


def _request_json(url: str, token: str = "", timeout: int = 25, max_bytes: int = 16 * 1024 * 1024):
    data, _mime, _final = _request(url, token=token, timeout=timeout, max_bytes=max_bytes)
    return json.loads(data.decode("utf-8"))


def _test_key_cb(value):
    token = (value or "").strip() or _read_key()
    try:
        _request(f"{API_ROOT}/models?limit=1", token=token, timeout=15, max_bytes=2 * 1024 * 1024)
        return "Civitai API connection succeeded. " + ("API key accepted." if token else "Public API access is working; no key was supplied.")
    except Exception as exc:
        return "Civitai API test failed: " + _short_error(exc)


# --------------------------------------------------------------------------
# SHA256 -> modelId
# --------------------------------------------------------------------------
def _hash_cache_entry(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None, None, ""
    fingerprint = f"{stat.st_size}:{stat.st_mtime_ns}"
    cache = _load_json(_HASH_LOOKUP_PATH, {})
    entry = cache.get(str(path.resolve())) if isinstance(cache, dict) else None
    if isinstance(entry, dict) and entry.get("fingerprint") == fingerprint:
        return entry, stat, fingerprint
    return None, stat, fingerprint


def _hash_cache_lookup(filename: str, lora_dir: str):
    """(modelId, status) from the on-disk cache only - never hashes, never calls the network.

    Returns None when the file still has to be hashed / looked up.
    """
    entry, _stat, _fp = _hash_cache_entry(Path(lora_dir) / filename)
    if not entry:
        return None
    model_id = str(entry.get("modelId") or "")
    if model_id.isdigit():
        return model_id, "resolved by SHA256 (cached)"
    if time.time() - float(entry.get("checked") or 0) < NEGATIVE_TTL:
        return "", str(entry.get("status") or "SHA256 not found on Civitai (cached)")
    return None   # old miss -> look again (the file may have been uploaded since)


def _resolve_model_id_by_hash(filename: str, lora_dir: str, token: str = "", progress=None) -> tuple[str, str]:
    """Resolve a missing modelId from the exact local SHA256 via Civitai by-hash.

    * successful lookups and real 404s are cached (404s expire after 7 days);
    * network errors / rate limits are NOT cached, so they are retried next time.
    """
    path = Path(lora_dir) / filename
    cached = _hash_cache_lookup(filename, lora_dir)
    if cached is not None:
        return cached
    entry, stat, fingerprint = _hash_cache_entry(path)
    if stat is None:
        return "", "file unavailable for hash lookup"

    sha256 = str((entry or {}).get("sha256") or "")
    try:
        if not sha256:
            digest = hashlib.sha256()
            done, last_pct = 0, -1
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
                    done += len(chunk)
                    if progress and stat.st_size:
                        pct = int(done * 100 / stat.st_size)
                        if pct // 5 != last_pct // 5:
                            last_pct = pct
                            progress(f"hashing {pct}%")
            sha256 = digest.hexdigest()
    except Exception as exc:
        return "", "SHA256 failed: " + _short_error(exc)

    if progress:
        progress("asking Civitai by hash")
    model_id, status, cacheable = "", "", True
    try:
        result = _request_json(f"{API_ROOT}/model-versions/by-hash/{sha256}", token=token,
                               timeout=30, max_bytes=4 * 1024 * 1024)
        model_id = str(result.get("modelId") or "").strip() if isinstance(result, dict) else ""
        status = "resolved by SHA256" if model_id.isdigit() else "hash matched but response had no modelId"
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            status = "SHA256 not found on Civitai"
        else:
            status, cacheable = _short_error(exc), False
    except Exception as exc:
        status, cacheable = _short_error(exc), False

    cache = dict(_load_json(_HASH_LOOKUP_PATH, {}) or {})
    cache[str(path.resolve())] = {          # sha256 is always kept: the (slow) hashing is never repeated
        "fingerprint": fingerprint, "sha256": sha256,
        "modelId": model_id if cacheable else "", "status": status,
        "checked": time.time() if cacheable else 0,
    }
    _save_json(_HASH_LOOKUP_PATH, cache)
    return model_id, status


# --------------------------------------------------------------------------
# "not available on Civitai" memory (so models without a video are not
# re-queried on every scan / every list refresh)
# --------------------------------------------------------------------------
def _neg_fresh(model_id: str, kind: str) -> bool:
    data = _load_json(_NEGATIVE_PATH, {})
    stamp = (data.get(str(model_id), {}) if isinstance(data, dict) else {}).get(kind)
    try:
        return bool(stamp) and time.time() - float(stamp) < NEGATIVE_TTL
    except Exception:
        return False


def _neg_mark(model_id: str, kind: str, present: bool = True) -> None:
    data = dict(_load_json(_NEGATIVE_PATH, {}) or {})
    entry = dict(data.get(str(model_id), {}))
    if present:
        entry[kind] = time.time()
    else:
        entry.pop(kind, None)
    if entry:
        data[str(model_id)] = entry
    else:
        data.pop(str(model_id), None)
    _save_json(_NEGATIVE_PATH, data)


# --------------------------------------------------------------------------
# Files that already sit NEXT TO the LoRA (written by other tools, e.g. Civitai Helper):
#   <stem>.preview.png | <stem>.preview.mp4 | <stem>.preview.1.mp4 ... | <stem>.civitai.info
# --------------------------------------------------------------------------
_LOCAL_EXT_KIND = {".jpg": "i", ".jpeg": "i", ".png": "i", ".webp": "i", ".gif": "i",
                   ".mp4": "v", ".webm": "v", ".mov": "v"}
_DIR_CACHE: dict = {}


def _dir_names(dirpath: str) -> list:
    try:
        mtime = os.stat(dirpath).st_mtime_ns
    except OSError:
        return []
    cached = _DIR_CACHE.get(dirpath)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        names = os.listdir(dirpath)
    except OSError:
        names = []
    _DIR_CACHE[dirpath] = (mtime, names)
    return names


def _sidecar_dirs(lora_dir: str, name: str) -> list:
    """Folders searched for <stem>.preview*: the LoRA's own folder, then the user's extra folders."""
    rel_dir = os.path.dirname(name)
    dirs = [os.path.dirname(os.path.join(lora_dir, name))]
    for extra in _read_ui_settings().get("extra_preview_dirs", []):
        for candidate in ((os.path.join(extra, rel_dir) if rel_dir else extra), extra):
            if candidate not in dirs:
                dirs.append(candidate)
    return dirs


def _local_sidecar_media(lora_dir: str, name: str) -> list:
    """[(kind, Path)] with kind 'i'/'v', in order: preview.*, preview.1.*, preview.2.* ..."""
    stem = os.path.splitext(os.path.basename(name))[0]
    pattern = re.compile(r"^" + re.escape(stem) + r"\.preview(?:\.(\d+))?(\.[A-Za-z0-9]+)$", re.IGNORECASE)
    for dirpath in _sidecar_dirs(lora_dir, name):
        found = []
        for filename in _dir_names(dirpath):
            match = pattern.match(filename)
            kind = _LOCAL_EXT_KIND.get(match.group(2).lower()) if match else None
            if not kind:
                continue
            number = int(match.group(1)) if match.group(1) else -1
            found.append((number, 0 if kind == "i" else 1, filename, kind, Path(dirpath) / filename))
        if found:
            found.sort(key=lambda x: x[:3])
            return [(kind, path) for _n, _o, _f, kind, path in found]
    return []


def _local_flags(local: list) -> dict:
    return {"image": any(k == "i" for k, _ in local),
            "video": any(k == "v" for k, _ in local),
            "gallery": len(local) >= 2}


def _modelid_from_info(lora_dir: str, name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    for dirpath in _sidecar_dirs(lora_dir, name):
        data = _load_json(Path(dirpath) / (stem + ".civitai.info"), {})
        model_id = str(data.get("modelId") or "").strip() if isinstance(data, dict) else ""
        if model_id.isdigit():
            return model_id
    return ""


def _known_model_id(module, name: str, lora_dir: str, cache: dict | None = None) -> tuple[str, str]:
    """modelId without hashing and without network: metadata -> .civitai.info -> hash cache.

    Returns (id, how). ("", "") means: unknown, a hash lookup is still needed.
    """
    metadata = module._lora_manager_metadata(name, lora_dir, cache) or {}
    model_id = str(metadata.get("modelId") or "").strip()
    if model_id.isdigit():
        return model_id, "metadata"
    model_id = _modelid_from_info(lora_dir, name)
    if model_id:
        return model_id, ".civitai.info"
    cached = _hash_cache_lookup(name, lora_dir)
    return cached if cached is not None else ("", "")


# --------------------------------------------------------------------------
# Civitai media lookup
# --------------------------------------------------------------------------
def _cache_root() -> Path:
    return Path(os.getcwd()) / "icons" / "lora_previews"


def _api_items(model_id: str, media_type: str, token: str, max_items: int | None = None) -> list[dict]:
    """Model gallery media. nsfw=X so the account's browsing permissions decide what is visible."""
    collected: list[dict] = []
    seen: set[str] = set()
    cursor = ""
    for _page in range(50):
        params = {"modelId": model_id, "nsfw": "X", "limit": 100}
        if media_type:
            params["type"] = media_type
        if cursor:
            params["cursor"] = cursor
        parsed = _request_json(f"{API_ROOT}/images?{urllib.parse.urlencode(params)}", token=token)
        page_items = parsed.get("items", []) if isinstance(parsed, dict) else []
        for item in page_items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url.startswith("https://") or url in seen:
                continue
            normalized = dict(item)
            normalized.setdefault("type", media_type or "image")
            seen.add(url)
            collected.append(normalized)
        if max_items and len(collected) >= max_items:
            break
        metadata = parsed.get("metadata", {}) if isinstance(parsed, dict) else {}
        next_cursor = str(metadata.get("nextCursor") or "").strip() if isinstance(metadata, dict) else ""
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return collected


def _api_version_items(model_id: str, token: str) -> list[dict]:
    """Preview media attached to model versions (fallback when /images is empty).

    /models/{id} already embeds `images` for every version, so the extra
    per-version request is only made when that array is missing.
    """
    model = _request_json(f"{API_ROOT}/models/{urllib.parse.quote(str(model_id), safe='')}",
                          token=token, timeout=20, max_bytes=8 * 1024 * 1024)
    versions = model.get("modelVersions", []) if isinstance(model, dict) else []
    collected: list[dict] = []
    seen: set[str] = set()
    for version in versions if isinstance(versions, list) else []:
        if not isinstance(version, dict):
            continue
        version_id = str(version.get("id") or "").strip()
        images = version.get("images")
        if not isinstance(images, list):
            if not version_id.isdigit():
                continue
            info = _request_json(f"{API_ROOT}/model-versions/{version_id}", token=token,
                                 timeout=20, max_bytes=8 * 1024 * 1024)
            images = info.get("images", []) if isinstance(info, dict) else []
        for item in images if isinstance(images, list) else []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if url.startswith("https://") and url not in seen:
                seen.add(url)
                normalized = dict(item)
                normalized.setdefault("type", "image")
                normalized.setdefault("modelVersionId", version_id)
                collected.append(normalized)
    return collected


def _first_url(items: list[dict], is_video: bool) -> str:
    for item in items:
        url = str(item.get("url") or "").strip()
        if not url.startswith("https://"):
            continue
        path = urllib.parse.urlparse(url).path.lower()
        kind = str(item.get("type", "")).lower()
        if is_video:
            if path.endswith(".mp4") or kind == "video":
                return url
        else:
            if kind == "video" or path.endswith((".mp4", ".webm", ".mov")):
                continue
            if path.endswith(IMAGE_EXTS) or kind == "image":
                return url
    return ""


def _find_preview_url(model_id: str, media_type: str, token: str) -> tuple[str, str]:
    """Model gallery first, then version-attached media."""
    is_video = media_type == "video"
    first_error = None
    try:
        url = _first_url(_api_items(model_id, media_type, token), is_video)
        if url:
            return url, "model gallery"
    except Exception as exc:
        first_error = exc
    try:
        url = _first_url(_api_version_items(model_id, token), is_video)
        if url:
            return url, "model version"
    except Exception as exc:
        raise (first_error or exc)
    if first_error is not None:
        raise first_error
    return "", ""


def _media_kind(item: dict) -> str:
    kind = str(item.get("type") or "").lower()
    path = urllib.parse.urlparse(str(item.get("url") or "").lower()).path
    if kind == "video" or path.endswith((".mp4", ".webm", ".mov")):
        return "video"
    if kind == "image" or path.endswith(IMAGE_EXTS):
        return "image"
    return ""


def _safe_download(url: str, destination: Path, is_video: bool, token: str = "") -> bool:
    limit = MAX_VIDEO_BYTES if is_video else MAX_IMAGE_BYTES
    data, mime, final_url = _request(url, token="", timeout=35, max_bytes=limit)
    if not data:
        return False
    mime = (mime or "").lower()
    url_path = urllib.parse.urlparse(final_url).path.lower()
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    is_mp4 = len(data) >= 12 and data[4:8] == b"ftyp"
    if is_video:
        if not (mime in ("video/mp4", "application/mp4") or url_path.endswith(".mp4") or is_mp4):
            return False
        suffix = ".mp4"
    else:
        if not (mime.startswith("image/") or url_path.endswith(IMAGE_EXTS) or is_jpeg or is_png or is_webp):
            return False
        if mime == "image/png" or url_path.endswith(".png") or is_png:
            suffix = ".png"
        elif mime == "image/webp" or url_path.endswith(".webp") or is_webp:
            try:
                from io import BytesIO
                from PIL import Image
                image = Image.open(BytesIO(data)).convert("RGB")
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=92)
                data = buffer.getvalue()
                suffix = ".jpg"
            except Exception:
                return False
        else:
            suffix = ".jpg"
    destination = destination.with_suffix(suffix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part")
    try:
        with open(temp, "wb") as handle:
            handle.write(data)
        os.replace(temp, destination)
        return True
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------
# gallery cache (extra media used by the thumbnail arrows)
# --------------------------------------------------------------------------
def _gallery_manifest_path(model_id: str) -> Path:
    return _cache_root() / f"{model_id}_gallery.json"


def _read_gallery_payload(model_id: str) -> dict:
    data = _load_json(_gallery_manifest_path(model_id), {})
    return data if isinstance(data, dict) else {}


def _read_gallery_manifest(model_id: str) -> list[dict]:
    items = _read_gallery_payload(model_id).get("items", [])
    return items if isinstance(items, list) else []


def _gallery_manifest_is_cached(model_id: str, limit: int) -> bool:
    payload = _read_gallery_payload(model_id)
    items = payload.get("items", [])
    if not items or int(payload.get("limit") or 0) < limit:
        return False
    root = _cache_root()
    return all(isinstance(i, dict) and i.get("file") and (root / str(i["file"])).is_file() for i in items)


def _download_ordered_gallery(model_id: str, token: str, progress=None, limit: int = 12) -> tuple[int, list[dict]]:
    """Download missing gallery media (up to `limit` items), keeping Civitai's order.

    Files are named after a hash of their URL, so a changed API order can never
    make an existing file look like a different image.
    """
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    prefs = _read_ui_settings()
    try:
        items = _api_items(model_id, "", token, max_items=limit * 3)
    except Exception:
        items = []
    if not items:
        items = _api_version_items(model_id, token)

    old = {str(e.get("url") or ""): e for e in _read_gallery_manifest(model_id) if isinstance(e, dict)}
    manifest, count = [], 0
    for item in items:
        if len(manifest) >= limit:
            break
        url = str(item.get("url") or "").strip()
        kind = _media_kind(item)
        if not kind or not url.startswith("https://"):
            continue
        if kind == "image" and not prefs["download_images"]:
            continue
        if kind == "video" and not prefs["download_videos"]:
            continue

        stem = f"{model_id}_gallery_{hashlib.sha1(url.encode()).hexdigest()[:10]}"
        names = [stem + ".mp4"] if kind == "video" else [stem + e for e in (".jpg", ".png")]
        known = str((old.get(url) or {}).get("file") or "")
        if known:
            names.insert(0, known)
        actual = next((root / n for n in names if (root / n).is_file()), None)

        if actual is None:
            if progress:
                progress(f"gallery {len(manifest) + 1}/{limit}: downloading {kind}")
            try:
                ok = _safe_download(url, root / (stem + (".mp4" if kind == "video" else ".jpg")), kind == "video", token)
            except Exception as exc:
                if progress:
                    progress(f"gallery {kind} failed - {_short_error(exc)}")
                ok = False
            if not ok:
                continue
            count += 1
            actual = next((root / n for n in names if (root / n).is_file()), None)
            if actual is None:
                continue
        manifest.append({"index": len(manifest) + 1, "type": kind, "file": actual.name, "url": url,
                         "versionId": item.get("modelVersionId")})

    payload = {"modelId": str(model_id), "limit": limit, "items": manifest}
    if _read_gallery_payload(model_id) != payload:
        _save_json(_gallery_manifest_path(model_id), payload)
    return count, manifest


# --------------------------------------------------------------------------
# status / ensure
# --------------------------------------------------------------------------
def _preview_status(model_id: str, prefs: dict | None = None, include_gallery: bool = False,
                    local_flags: dict | None = None) -> dict:
    """kind -> ok | local | missing | unavailable (Civitai has none) | disabled

    `local_flags` = what already exists next to the LoRA (see _local_flags).
    """
    prefs = prefs or _read_ui_settings()
    local_flags = local_flags or {}
    root = _cache_root()
    model_id = model_id if str(model_id).isdigit() else ""

    def pick(kind, cached_ok):
        if local_flags.get(kind):
            return "local"
        if cached_ok:
            return "ok"
        return "unavailable" if model_id and _neg_fresh(model_id, kind) else "missing"

    status = {}
    status["image"] = "disabled" if not prefs["download_images"] else pick(
        "image", bool(model_id) and any((root / (model_id + e)).is_file() for e in IMAGE_EXTS))
    status["video"] = "disabled" if not prefs["download_videos"] else pick(
        "video", bool(model_id) and (root / (model_id + ".mp4")).is_file())
    if include_gallery:
        status["gallery"] = "disabled" if not prefs["download_gallery"] else pick(
            "gallery", bool(model_id) and _gallery_manifest_is_cached(model_id, prefs["gallery_limit"]))
    return status


_STATE_WORDS = {"ok": "cached", "local": "found next to LoRA", "missing": "missing", "unavailable": "not on Civitai", "disabled": "disabled"}


def _format_status(status: dict) -> str:
    return "; ".join(f"{k.title()}: {_STATE_WORDS[v]}" for k, v in status.items())


def ensure_model_previews(model_id: str, force: bool = False, progress=None, include_gallery: bool = False,
                          local_flags: dict | None = None) -> tuple[int, str]:
    """Download only what is missing. Returns (files_downloaded, status text)."""
    model_id = str(model_id or "").strip()
    if not model_id.isdigit():
        return 0, "No valid Civitai model ID found in LoRA Manager metadata."

    prefs = _read_ui_settings()
    status = _preview_status(model_id, prefs, include_gallery, local_flags)
    missing = [k for k, v in status.items() if v == "missing"]
    if not missing:
        return 0, _format_status(status)

    now = time.time()
    with _CHECK_LOCK:
        previous = _CHECKED.get(model_id)
        if not force and previous and now - previous[0] < 180:
            return 0, previous[1]
        _CHECKED[model_id] = (now, "Checking Civitai…")

    token = _read_key()
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    downloaded, notes = 0, {}
    try:
        for kind in ("image", "video"):
            if kind not in missing:
                continue
            if progress:
                progress(f"checking {kind}")
            try:
                url, source = _find_preview_url(model_id, kind, token)
                target = root / (model_id + (".mp4" if kind == "video" else ".jpg"))
                if not url:
                    _neg_mark(model_id, kind)
                    notes[kind] = "not on Civitai"
                elif _safe_download(url, target, kind == "video", token):
                    downloaded += 1
                    _neg_mark(model_id, kind, present=False)
                    notes[kind] = "downloaded" + (" (version fallback)" if source == "model version" else "")
                else:
                    _neg_mark(model_id, kind)
                    notes[kind] = "found, but not a supported file"
            except Exception as exc:          # transient problem -> not remembered, retried next time
                notes[kind] = "error: " + _short_error(exc)

        if "gallery" in missing:
            if progress:
                progress("checking gallery")
            try:
                count, manifest = _download_ordered_gallery(model_id, token, progress, prefs["gallery_limit"])
                downloaded += count
                if manifest:
                    notes["gallery"] = f"{len(manifest)} items" + (f" ({count} new)" if count else "")
                else:
                    _neg_mark(model_id, "gallery")
                    notes["gallery"] = "no compatible media on Civitai"
            except Exception as exc:
                notes["gallery"] = "error: " + _short_error(exc)

        parts = [f"{k.title()}: {notes[k]}" if k in notes else f"{k.title()}: {_STATE_WORDS[v]}"
                 for k, v in status.items()]
        text = "; ".join(parts)
    except Exception as exc:
        text = _short_error(exc)
    with _CHECK_LOCK:
        _CHECKED[model_id] = (time.time(), text)
    return downloaded, text


# --------------------------------------------------------------------------
# lazy auto-download: ONE worker, so opening a big LoRA folder cannot start
# hundreds of simultaneous Civitai requests (rate limit)
# --------------------------------------------------------------------------
_AUTO_QUEUE: "queue.Queue[tuple]" = queue.Queue()
_AUTO_PENDING: set[str] = set()
_AUTO_THREAD: threading.Thread | None = None


def _auto_worker():
    while True:
        model_id, flags = _AUTO_QUEUE.get()
        try:
            ensure_model_previews(model_id, force=True, include_gallery=False, local_flags=flags)
        except Exception:
            pass
        finally:
            with _CHECK_LOCK:
                _AUTO_PENDING.discard(model_id)
        time.sleep(0.4)


def _start_model_download(model_id: str, local_flags: dict | None = None) -> None:
    global _AUTO_THREAD
    prefs = _read_ui_settings()
    model_id = str(model_id or "").strip()
    if not prefs["auto_download"] or not model_id.isdigit():
        return
    if "missing" not in _preview_status(model_id, prefs, False, local_flags).values():
        return
    with _CHECK_LOCK:
        previous = _CHECKED.get(model_id)
        if model_id in _AUTO_PENDING or (previous and time.time() - previous[0] < 180):
            return
        _AUTO_PENDING.add(model_id)
        _CHECKED[model_id] = (time.time(), "Queued for background download")
        if _AUTO_THREAD is None or not _AUTO_THREAD.is_alive():
            _AUTO_THREAD = threading.Thread(target=_auto_worker, daemon=True)
            _AUTO_THREAD.start()
    _AUTO_QUEUE.put((model_id, local_flags))


# --------------------------------------------------------------------------
# streaming scan / download (Gradio generators)
# --------------------------------------------------------------------------
def _run_threaded(work, wrap=lambda m: m):
    """Run work(report) in a thread; yield progress strings; return its result."""
    events: queue.Queue = queue.Queue()

    def target():
        try:
            events.put(("done", work(lambda m: events.put(("p", str(m))))))
        except Exception as exc:
            events.put(("err", exc))

    threading.Thread(target=target, daemon=True).start()
    while True:
        kind, payload = events.get()
        if kind == "p":
            yield wrap(payload)
        elif kind == "err":
            raise payload
        else:
            return payload


def _hash_gen(prefix: str, name: str, lora_dir: str, token: str):
    yield f"{prefix}\nStage: no model ID found - hashing file..."
    result = yield from _run_threaded(
        lambda report: _resolve_model_id_by_hash(name, lora_dir, token, report),
        wrap=lambda m: f"{prefix}\nStage: {m}",
    )
    return result


def _inspect_gen(prefix: str, name: str, lora_dir: str, cache: dict, token: str, prefs: dict):
    """1) look at files already next to the LoRA, 2) only if something is missing and no
    model ID is known: hash + by-hash lookup. Returns (model_id, how, local_flags, status)."""
    flags = _local_flags(_local_sidecar_media(lora_dir, name))
    model_id, how = _known_model_id(_PLUGIN_MODULE, name, lora_dir, cache)
    status = _preview_status(model_id, prefs, True, flags)
    if "missing" in status.values() and not model_id and not how:
        model_id, how = yield from _hash_gen(prefix, name, lora_dir, token)
        status = _preview_status(model_id, prefs, True, flags)
    return model_id, how, flags, status


def _scan_missing_stream(lora_dir):
    try:
        module = _PLUGIN_MODULE
        if not lora_dir or not os.path.isdir(lora_dir):
            yield "Active LoRA folder was not found."
            return
        names = module._scan_dir(lora_dir)
        total = len(names)
        prefs, token, cache = _read_ui_settings(), _read_key(), {}
        complete = miss_img = miss_vid = miss_gal = no_id = 0
        lines = []
        yield f"Starting preview scan · 0/{total}"
        for i, name in enumerate(names, 1):
            prefix = f"[{i}/{total}] {name}"
            try:
                yield f"{prefix}\nStage: looking for local previews..."
                model_id, how, _flags, status = yield from _inspect_gen(prefix, name, lora_dir, cache, token, prefs)
                miss = [k for k, v in status.items() if v == "missing"]
                if miss and not model_id.isdigit():
                    no_id += 1
                    lines.append(f"{name}: missing {', '.join(miss)}, no model ID ({how or 'not found'})")
                    yield f"{prefix}\nResult: missing {', '.join(miss)} - no model ID ({how or 'not found'})"
                    continue
                miss_img += "image" in miss
                miss_vid += "video" in miss
                miss_gal += "gallery" in miss
                complete += not miss
                tag = f" [{model_id}]" if model_id else ""
                lines.append(f"{name}{tag}: " + ("complete · " if not miss else "") + _format_status(status))
                yield f"{prefix}{tag}\n{_format_status(status)}"
            except Exception as exc:
                no_id += 1
                lines.append(f"{name}: ERROR - {_short_error(exc)}")
                yield f"{prefix}\nError: {_short_error(exc)}"
        yield (
            f"Scan completed · {total} LoRAs\nComplete: {complete} · Missing images: {miss_img} · "
            f"Missing videos: {miss_vid} · Missing gallery: {miss_gal} · Missing + no model ID: {no_id}\n\n"
            + "\n".join(lines[:120])
        )
    except Exception as exc:
        yield "Scan failed: " + _short_error(exc)


def _download_all_stream(lora_dir):
    """Use local files first; hash only when something is missing and no ID is known;
    download only what is missing."""
    try:
        module = _PLUGIN_MODULE
        if not lora_dir or not os.path.isdir(lora_dir):
            yield "No active LoRA directory was found."
            return
        names = module._scan_dir(lora_dir)
        total = len(names)
        if not total:
            yield "No LoRA files found in the active directory."
            return
        prefs, token, cache = _read_ui_settings(), _read_key(), {}
        processed = downloaded = skipped = no_id = errors = 0
        lines = []
        yield f"Starting Download Missing · 0/{total}"
        for i, name in enumerate(names, 1):
            prefix = f"[{i}/{total}] {name}"
            try:
                yield f"{prefix}\nStage: looking for local previews..."
                model_id, how, flags, status = yield from _inspect_gen(prefix, name, lora_dir, cache, token, prefs)
                missing = [k for k, v in status.items() if v == "missing"]
                if not missing:
                    skipped += 1
                    lines.append(f"{name}: SKIPPED - nothing missing ({_format_status(status)})")
                    yield f"{prefix}\nResult: SKIPPED - nothing missing ({_format_status(status)})"
                    continue
                if not model_id.isdigit():
                    no_id += 1
                    lines.append(f"{name}: SKIPPED - missing {', '.join(missing)}, no model ID ({how or 'not found'})")
                    yield f"{prefix}\nResult: no model ID ({how or 'not found'})"
                    continue
                processed += 1
                head = f"{prefix} · Model {model_id}"
                yield f"{head}\nStage: downloading missing {', '.join(missing)}..."
                count, text = yield from _run_threaded(
                    lambda report, mid=model_id, fl=flags: ensure_model_previews(
                        mid, force=True, progress=report, include_gallery=True, local_flags=fl),
                    wrap=lambda m, h=head: f"{h}\nStage: {m}",
                )
                downloaded += count
                lines.append(f"{name} [{model_id}]: {text}")
                yield f"{head}\nResult: {text}"
                time.sleep(0.2)
            except Exception as exc:
                errors += 1
                lines.append(f"{name}: ERROR - {_short_error(exc)}")
                yield f"{prefix}\nError: {_short_error(exc)}"
        yield (
            f"Download Missing finished · Scanned: {total} · Processed: {processed} · "
            f"Downloaded files: {downloaded} · Already complete: {skipped} · "
            f"No ID: {no_id} · Errors: {errors}\n\n" + "\n".join(lines[:120])
        )
    except Exception as exc:
        yield "Download Missing failed: " + _short_error(exc)


def _current_lora_dir(plugin_instance, state_value=None):
    """Same resolution order as the plugin: the LIVE session state first.

    (`state_component.value` is only the initial value of gr.State, so after a
    model switch it would point to the wrong folder - the state is therefore
    passed in as a real event input.)
    """
    try:
        get_ld = getattr(plugin_instance, "get_lora_dir", None)
        get_smt = getattr(plugin_instance, "get_state_model_type", None)
        if get_ld and get_smt and state_value is not None:
            model_type = get_smt(state_value)
            path = get_ld(model_type) if model_type else ""
            if path and os.path.isdir(path):
                return os.path.abspath(path)
    except Exception:
        pass
    hint = getattr(plugin_instance, "lora_dir", "") or ""
    return os.path.abspath(hint) if hint and os.path.isdir(hint) else ""


# --------------------------------------------------------------------------
# thumbnail arrows
# --------------------------------------------------------------------------
_THUMB_CSS = """<style>
#lo_lora_list .lo-lora-thumb .civ-nav{position:absolute;top:50%;transform:translateY(-50%);z-index:5;
 width:26px;height:26px;min-width:0;padding:0;border:0;border-radius:50%;cursor:pointer;
 background:rgba(0,0,0,.55);color:#fff;font-size:18px;line-height:26px;text-align:center;
 opacity:0;transition:opacity .15s}
#lo_lora_list .lo-lora-thumb .civ-prev{left:4px}
#lo_lora_list .lo-lora-thumb .civ-next{right:4px}
#lo_lora_list .lo-lora-item:hover .civ-nav{opacity:1}
#lo_lora_list .lo-lora-thumb .civ-nav:hover{background:rgba(0,0,0,.8)}
#lo_lora_list .lo-lora-thumb .civ-count{position:absolute;top:4px;right:6px;z-index:5;padding:0 6px;
 border-radius:8px;background:rgba(0,0,0,.55);color:#fff;font-size:11px;line-height:18px;pointer-events:none}
</style>"""

_THUMB_JS = r"""
() => {
  if (window.__civThumbNav) return;
  window.__civThumbNav = function(btn, dir) {
    const thumb = btn.closest('.lo-lora-thumb');
    if (!thumb) return;
    let items = [];
    try { items = JSON.parse(thumb.dataset.civItems || '[]'); } catch (_) {}
    if (items.length < 2) return;
    let idx = parseInt(thumb.dataset.civIndex || '0', 10) || 0;
    idx = (idx + dir + items.length) % items.length;
    thumb.dataset.civIndex = String(idx);
    const item = items[idx];
    let media = thumb.querySelector('.lo-lora-thumb-img');
    if (media && media.__loThumbTimer) { clearInterval(media.__loThumbTimer); media.__loThumbTimer = null; }
    const wantVideo = item.t === 'v';
    const isVideo = !!media && media.tagName === 'VIDEO';
    if (!media || wantVideo !== isVideo) {
      const el = document.createElement(wantVideo ? 'video' : 'img');
      el.className = 'lo-lora-thumb-img';
      if (wantVideo) {
        el.muted = true; el.loop = true; el.autoplay = true; el.playsInline = true;
        el.setAttribute('muted', ''); el.setAttribute('playsinline', '');
      } else { el.alt = ''; el.decoding = 'async'; }
      if (media) media.replaceWith(el); else thumb.insertBefore(el, thumb.firstChild);
      media = el;
    }
    media.removeAttribute('data-preview-images');
    media.dataset.defaultSrc = item.u;
    media.setAttribute('src', wantVideo && item.u.indexOf('#') < 0 ? item.u + '#t=0.1' : item.u);
    if (wantVideo && media.play) { const p = media.play(); if (p && p.catch) p.catch(() => {}); }
    const c = thumb.querySelector('.civ-count');
    if (c) c.textContent = (idx + 1) + ' / ' + items.length;
  };
}
"""


def _civ_media_for(module, name: str, lora_dir: str, meta_cache: dict) -> list[dict]:
    """Media of one LoRA as [{'t': 'i'|'v', 'u': url}, ...].

    Files next to the LoRA (<stem>.preview*.*) win; otherwise the files downloaded into
    icons/lora_previews for its Civitai model ID are used."""
    files = list(_local_sidecar_media(lora_dir, name))
    if not files:
        model_id, _how = _known_model_id(module, name, lora_dir, meta_cache)
        if model_id.isdigit():
            root = _cache_root()
            for entry in _read_gallery_manifest(model_id):
                if isinstance(entry, dict) and (root / str(entry.get("file", ""))).is_file():
                    files.append(("v" if entry.get("type") == "video" else "i", root / str(entry["file"])))
            if not files:
                image = next((root / (model_id + e) for e in IMAGE_EXTS if (root / (model_id + e)).is_file()), None)
                if image:
                    files.append(("i", image))
                if (root / (model_id + ".mp4")).is_file():
                    files.append(("v", root / (model_id + ".mp4")))
    out = []
    for kind, path in files:
        try:
            url = module._gradio_file_url(str(path))
        except Exception:
            url = ""
        if url:
            out.append({"t": kind, "u": url})
    return out


_ITEM_RE = re.compile(r"<div class='lo-lora-item[^']*' data-lora='([^']*)'")
_SRC_RE = re.compile(r"<(?:img|video)\b[^>]*?\bsrc='([^']*)'", re.IGNORECASE)
_THUMB_OPEN = "<div class='lo-lora-thumb'>"
_HOVER_PLAY = " onmouseenter='this.play&&this.play().catch(function(){})' onmouseleave='this.pause&&this.pause()'"


def _thumb_tag(item: dict) -> str:
    url = html_lib.escape(item["u"], quote=True)
    if item["t"] == "v":
        return (f"<video class='lo-lora-thumb-img' src='{url}#t=0.1' data-default-src='{url}'{_HOVER_PLAY} "
                "muted loop playsinline preload='metadata'></video>")
    return (f"<img class='lo-lora-thumb-img' src='{url}' data-default-src='{url}' "
            "loading='lazy' decoding='async' alt=''>")


_DIAG_SEEN: set = set()


def _print_diag(lora_dir: str, diag: dict) -> None:
    """One console line per (folder, result) so a wrong folder / file name is easy to spot."""
    key = (lora_dir, diag["total"], diag["local"])
    if not diag["total"] or key in _DIAG_SEEN:
        return
    _DIAG_SEEN.add(key)
    line = (f"[Civitai Preview v{VERSION}] folder: {lora_dir} | local .preview files found for "
            f"{diag['local']} of {diag['total']} LoRAs shown")
    if diag["missing_example"]:
        example = diag["missing_example"]
        folder = os.path.dirname(os.path.join(lora_dir, example))
        sample = [n for n in _dir_names(folder) if ".preview" in n.lower()][:4]
        line += (f"\n    e.g. none found for '{example}' (looked in: {', '.join(_sidecar_dirs(lora_dir, example))});"
                 f" '.preview' files in that folder: {sample or 'none'}")
    print(line)


def _add_thumb_arrows(module, html: str, lora_dir: str) -> str:
    if not isinstance(html, str) or _THUMB_OPEN not in html or not lora_dir:
        return html
    meta_cache: dict = {}
    default_fn = getattr(module, "_default_thumbnail_url", None)
    try:
        default_url = default_fn() if callable(default_fn) else ""
    except Exception:
        default_url = ""
    parts = re.split(r"(?=<div class='lo-lora-item)", html)
    changed = False
    diag = {"total": 0, "local": 0, "missing_example": ""}
    for idx, seg in enumerate(parts):
        match = _ITEM_RE.match(seg)
        if not match or _THUMB_OPEN not in seg:
            continue
        lora_name = html_lib.unescape(match.group(1))
        diag["total"] += 1
        try:
            if _local_sidecar_media(lora_dir, lora_name):
                diag["local"] += 1
            elif not diag["missing_example"]:
                diag["missing_example"] = lora_name
            media = _civ_media_for(module, lora_name, lora_dir, meta_cache)
        except Exception:
            continue
        if not media:
            continue
        start = seg.index(_THUMB_OPEN)
        end = seg.find("</div>", start + len(_THUMB_OPEN))
        if end < 0:
            continue
        inner = seg[start + len(_THUMB_OPEN):end]
        src = _SRC_RE.search(seg)
        current = html_lib.unescape(src.group(1)).split("#")[0] if src else ""
        if not current or (default_url and current == default_url):
            # the list shows the blank default thumbnail: show the first real media instead
            items = list(media)
            inner = _thumb_tag(items[0])
        else:
            items = [{"t": "v" if re.search(r"\.mp4$", current, re.I) else "i", "u": current}]
            items += [m for m in media if m["u"] != current]
        controls = ""
        opener = _THUMB_OPEN
        if len(items) >= 2:
            attr = html_lib.escape(json.dumps(items, separators=(",", ":")), quote=True)
            opener = f"<div class='lo-lora-thumb' data-civ-items='{attr}' data-civ-index='0'>"
            controls = (
                f"<span class='civ-count'>1 / {len(items)}</span>"
                "<button type='button' class='civ-nav civ-prev' draggable='false' title='Previous' "
                "onclick='event.stopPropagation();event.preventDefault();window.__civThumbNav&&window.__civThumbNav(this,-1)'>&#8249;</button>"
                "<button type='button' class='civ-nav civ-next' draggable='false' title='Next' "
                "onclick='event.stopPropagation();event.preventDefault();window.__civThumbNav&&window.__civThumbNav(this,1)'>&#8250;</button>"
            )
        elif inner == seg[start + len(_THUMB_OPEN):end]:
            continue
        parts[idx] = seg[:start] + opener + inner + controls + seg[end:]
        changed = True
    _print_diag(lora_dir, diag)
    if not changed:
        return html
    result = "".join(parts)
    stripped = result.rstrip()
    if stripped.endswith("</div>"):
        return stripped[:-6] + _THUMB_CSS + "</div>"
    return result + _THUMB_CSS


# --------------------------------------------------------------------------
# patch entry point
# --------------------------------------------------------------------------
def apply(plugin_module) -> None:
    """Patch the existing Settings, Group action row and LoRA thumbnails in place."""
    global _PATCHED, _PLUGIN_MODULE
    if _PATCHED:
        return
    _PLUGIN_MODULE = plugin_module

    # 1) local previews first, lazy download when a LoRA preview is shown
    original_preview = getattr(plugin_module, "_lora_manager_preview_url", None)
    if callable(original_preview) and not getattr(original_preview, "_civitai_patched", False):
        def preview_with_download(real_name, lora_dir, cache=None):
            try:
                local = _local_sidecar_media(lora_dir, real_name)
                model_id, _how = _known_model_id(plugin_module, real_name, lora_dir, cache)
                if model_id.isdigit():
                    _start_model_download(model_id, _local_flags(local))   # never hashes in the UI callback
                if local:                                                # files next to the LoRA win
                    kind, path = next(((k, p) for k, p in local if k == "i"), local[0])
                    url = plugin_module._gradio_file_url(str(path))
                    if url:
                        return url
            except Exception:
                pass
            return original_preview(real_name, lora_dir, cache)
        preview_with_download._civitai_patched = True
        plugin_module._lora_manager_preview_url = preview_with_download

    # 2) arrows on the thumbnails of the LoRA list
    original_list_html = getattr(plugin_module, "_lora_list_html", None)
    if callable(original_list_html) and not getattr(original_list_html, "_civ_arrows", False):
        def list_html_with_arrows(*args, **kwargs):
            result = original_list_html(*args, **kwargs)
            lora_dir = kwargs.get("lora_dir") or (args[7] if len(args) > 7 else "")
            try:
                return _add_thumb_arrows(plugin_module, result, lora_dir)
            except Exception as exc:
                print(f"[Civitai Preview] thumbnail arrows skipped: {exc}")
                return result
        list_html_with_arrows._civ_arrows = True
        plugin_module._lora_list_html = list_html_with_arrows

    original_bind_js = getattr(plugin_module, "_lora_list_bind_js", None)
    if callable(original_bind_js) and not getattr(original_bind_js, "_civ_arrows", False):
        def bind_js_with_arrows():
            return "() => { (" + original_bind_js().strip() + ")(); (" + _THUMB_JS.strip() + ")(); }"
        bind_js_with_arrows._civ_arrows = True
        plugin_module._lora_list_bind_js = bind_js_with_arrows

    # 3) UI controls (Settings + Group action row)
    cls = getattr(plugin_module, "LoraOrganizerPlugin", None)
    if cls is None or not hasattr(cls, "_build_ui"):
        print("[Civitai Preview] LoraOrganizerPlugin._build_ui not found.")
        _PATCHED = True
        return
    original_build_ui = cls._build_ui
    if getattr(original_build_ui, "_civitai_injected", False):
        _PATCHED = True
        return

    gr = plugin_module.gr

    def build_ui_with_civitai_controls(self, *args, **kwargs):
        original_button, original_accordion = gr.Button, gr.Accordion
        original_row, original_column = gr.Row, gr.Column
        refs: dict = {}
        state_comp = getattr(self, "state", None)
        state_comp = state_comp if hasattr(state_comp, "_id") else None

        def add_group_controls():
            with original_column():
                with original_row():
                    refs["scan_button"] = original_button(
                        "Check Previews", size="sm", min_width=0, elem_id="lo_civitai_scan_previews")
                    refs["download_button"] = original_button(
                        "Download Missing", size="sm", min_width=0,
                        variant="primary", elem_id="lo_civitai_download_missing")
                refs["download_status"] = gr.Textbox(
                    label="Civitai Preview Status", value="Ready",
                    interactive=False, lines=2, elem_id="lo_civitai_download_status")

                # Must be real generator functions (not lambdas returning one),
                # otherwise Gradio prints the generator's repr.
                def scan_stream_callback(state_value=None):
                    yield from _scan_missing_stream(_current_lora_dir(self, state_value))

                def download_stream_callback(state_value=None):
                    yield from _download_all_stream(_current_lora_dir(self, state_value))

                inputs = [state_comp] if state_comp is not None else []
                refs["scan_button"].click(fn=scan_stream_callback, inputs=inputs, outputs=[refs["download_status"]])
                refs["download_button"].click(fn=download_stream_callback, inputs=inputs, outputs=[refs["download_status"]])

        def patched_button(*b_args, **b_kwargs):
            button = original_button(*b_args, **b_kwargs)
            label = b_args[0] if b_args else b_kwargs.get("value", "")
            if label == "📋 Assign LoRAs To Group":
                refs["insert_controls_after_this_row"] = True
            return button

        class RowProxy:
            def __init__(self, component):
                self._component = component

            def __enter__(self):
                return self._component.__enter__()

            def __exit__(self, exc_type, exc, tb):
                result = self._component.__exit__(exc_type, exc, tb)
                if (exc_type is None and refs.pop("insert_controls_after_this_row", False)
                        and not refs.get("group_controls_added")):
                    refs["group_controls_added"] = True
                    add_group_controls()
                return result

            def __getattr__(self, name):
                return getattr(self._component, name)

        class AccordionProxy:
            def __init__(self, component, title):
                self._component = component
                self._title = title

            def __enter__(self):
                entered = self._component.__enter__()
                if self._title == "⚙️ Settings" and not refs.get("settings_added"):
                    refs["settings_added"] = True
                    prefs = _read_ui_settings()
                    gr.Markdown("### Civitai Preview Downloader")
                    gr.Markdown("Your API key is stored locally in your user profile and is never saved in the plugin folder or repository.")
                    with original_row():
                        refs["api_key"] = gr.Textbox(label="Civitai API Key", placeholder="Paste API key",
                                                     type="password", value="", scale=4)
                        refs["save_key"] = original_button("Save API Key", size="sm")
                        refs["test_key"] = original_button("Test API", size="sm")
                    refs["key_status"] = gr.Textbox(
                        label="API Key Status",
                        value=("Saved: ••••••••••••" if _read_key() else "No API key saved"),
                        interactive=False, lines=1)
                    refs["auto_download"] = gr.Checkbox(
                        value=prefs["auto_download"],
                        label="Automatically download image/video previews when a LoRA preview is displayed")
                    with original_row():
                        refs["download_images"] = gr.Checkbox(value=prefs["download_images"], label="Download images")
                        refs["download_videos"] = gr.Checkbox(value=prefs["download_videos"], label="Download videos")
                    with original_row():
                        refs["download_gallery"] = gr.Checkbox(
                            value=prefs["download_gallery"],
                            label="Also download extra gallery media for the thumbnail < > arrows (via Download Missing)")
                        refs["gallery_limit"] = gr.Number(
                            value=prefs["gallery_limit"], precision=0, minimum=1, maximum=100,
                            label="Max gallery items per LoRA")
                    refs["extra_dirs"] = gr.Textbox(
                        value="\n".join(prefs["extra_preview_dirs"]), lines=2,
                        label="Extra folders that already contain <name>.preview.* / <name>.civitai.info (one per line, optional)")
                    refs["save_prefs"] = original_button("Save Download Settings", size="sm")
                    refs["save_key"].click(fn=_save_key_cb, inputs=[refs["api_key"]], outputs=[refs["key_status"]])
                    refs["test_key"].click(fn=_test_key_cb, inputs=[refs["api_key"]], outputs=[refs["key_status"]])
                    refs["save_prefs"].click(
                        fn=_save_preferences_cb,
                        inputs=[refs["auto_download"], refs["download_images"], refs["download_videos"],
                                refs["download_gallery"], refs["gallery_limit"], refs["extra_dirs"]],
                        outputs=[refs["key_status"]])
                return entered

            def __exit__(self, exc_type, exc, tb):
                return self._component.__exit__(exc_type, exc, tb)

            def __getattr__(self, name):
                return getattr(self._component, name)

        def patched_row(*r_args, **r_kwargs):
            return RowProxy(original_row(*r_args, **r_kwargs))

        def patched_accordion(*a_args, **a_kwargs):
            title = a_args[0] if a_args else a_kwargs.get("label", "")
            return AccordionProxy(original_accordion(*a_args, **a_kwargs), title)

        gr.Button, gr.Row, gr.Accordion = patched_button, patched_row, patched_accordion
        try:
            return original_build_ui(self, *args, **kwargs)
        finally:
            gr.Button, gr.Row, gr.Accordion = original_button, original_row, original_accordion

    build_ui_with_civitai_controls._civitai_injected = True
    cls._build_ui = build_ui_with_civitai_controls
    _PATCHED = True
    print(f"[Civitai Preview v{VERSION}] Integrated: Settings, Group action row, thumbnail arrows, local .preview.* support.")
