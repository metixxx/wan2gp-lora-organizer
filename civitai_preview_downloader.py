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
VERSION = "1.13"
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
    model_id, version_id, status, cacheable = "", "", "", True
    try:
        result = _request_json(f"{API_ROOT}/model-versions/by-hash/{sha256}", token=token,
                               timeout=30, max_bytes=4 * 1024 * 1024)
        model_id = str(result.get("modelId") or "").strip() if isinstance(result, dict) else ""
        version_id = str(result.get("id") or "").strip() if isinstance(result, dict) else ""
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
        "versionId": version_id if (cacheable and version_id.isdigit()) else "",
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


_OVERRIDES_PATH = _STATE_DIR / "civitai_manual_links.json"


def _override(lora_dir: str, name: str) -> dict:
    """User's choice for one LoRA: {"model", "version"} (manual link), {"ignore": True}, or {}."""
    data = _load_json(_OVERRIDES_PATH, {}) or {}
    return data.get(_default_key(lora_dir, name)) or {}


def _set_override(lora_dir: str, name: str, value: dict) -> None:
    with _FILE_LOCK:
        data = dict(_load_json(_OVERRIDES_PATH, {}) or {})
        if value:
            data[_default_key(lora_dir, name)] = value
        else:
            data.pop(_default_key(lora_dir, name), None)
        _save_json(_OVERRIDES_PATH, data)


def _known_model_id(module, name: str, lora_dir: str, cache: dict | None = None) -> tuple[str, str]:
    """modelId without hashing and without network: metadata -> .civitai.info -> hash cache.

    Returns (id, how). ("", "") means: unknown, a hash lookup is still needed.
    """
    chosen = _override(lora_dir, name)
    if chosen:
        return ("", "ignored by you") if chosen.get("ignore") else (chosen["model"], "manual link")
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


_VERSION_MEDIA: dict = {}


def _version_media_cached(version_id: str, token: str) -> list[dict]:
    """Media Civitai shows for one model version (the same set as the version's page), cached 5 min."""
    hit = _VERSION_MEDIA.get(version_id)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    info = _request_json(f"{API_ROOT}/model-versions/{urllib.parse.quote(str(version_id), safe='')}",
                         token=token, timeout=25, max_bytes=8 * 1024 * 1024)
    raw = info.get("images", []) if isinstance(info, dict) else []
    items = [dict(i) for i in raw if isinstance(i, dict)] if isinstance(raw, list) else []
    _VERSION_MEDIA[version_id] = (time.time(), items)
    return items


def _find_preview_url(model_id: str, media_type: str, token: str, version_id: str = "") -> tuple[str, str]:
    """The LoRA's own version first (when known), else the model gallery, then version-attached media."""
    is_video = media_type == "video"
    if str(version_id).isdigit():
        # the exact version is known: never borrow another version's media
        return _first_url(_version_media_cached(str(version_id), token), is_video), "exact version"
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


def _download_ordered_gallery(model_id: str, token: str, progress=None, limit: int = 12,
                              version_id: str = "") -> tuple[int, list[dict]]:
    """Download missing gallery media (up to `limit` items), keeping Civitai's order.

    Files are named after a hash of their URL, so a changed API order can never
    make an existing file look like a different image.
    """
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    prefs = _read_ui_settings()
    items = []
    if str(version_id).isdigit():
        try:
            items = list(_version_media_cached(str(version_id), token))
        except Exception:
            items = []
    if not items:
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
                          local_flags: dict | None = None, version_id: str = "") -> tuple[int, str]:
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
                url, source = _find_preview_url(model_id, kind, token, version_id)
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
                count, manifest = _download_ordered_gallery(model_id, token, progress, prefs["gallery_limit"], version_id)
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
        model_id, flags, version_id = _AUTO_QUEUE.get()
        try:
            ensure_model_previews(model_id, force=True, include_gallery=False, local_flags=flags,
                                  version_id=version_id)
        except Exception:
            pass
        finally:
            with _CHECK_LOCK:
                _AUTO_PENDING.discard(model_id)
        time.sleep(0.4)


def _start_model_download(model_id: str, local_flags: dict | None = None, version_id: str = "") -> None:
    global _AUTO_THREAD
    prefs = _read_ui_settings()
    model_id = str(model_id or "").strip()
    if not prefs["auto_download"] or not model_id.isdigit() or not str(version_id).isdigit():
        return      # never guess from the model-wide gallery: it mixes other versions' media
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
    _AUTO_QUEUE.put((model_id, local_flags, version_id))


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


def _bulk_status(lora_dir: str, name: str, prefs: dict, version_id: str = "") -> tuple[dict, list]:
    """State of one LoRA for Check Previews / Download Missing.

    Only the .preview.* files of this LoRA count. The old plugin cache is keyed by model ID, so it can
    hold another version's media and is deliberately ignored here.
    Returns (status, missing kinds).
    """
    flags = _local_flags(_local_sidecar_media(lora_dir, name))
    version_id = version_id or _cached_version_id(lora_dir, name)
    status = {}
    for kind, pref in (("image", "download_images"), ("video", "download_videos"), ("gallery", "download_gallery")):
        if not prefs[pref]:
            status[kind] = "disabled"
        elif flags[kind]:
            status[kind] = "local"
        elif version_id and _neg_fresh("v" + version_id, kind):
            status[kind] = "unavailable"
        else:
            status[kind] = "missing"
    return status, [k for k, v in status.items() if v == "missing"]


def _scan_missing_stream(lora_dir):
    """Report only: no hashing, no network."""
    try:
        module = _PLUGIN_MODULE
        if not lora_dir or not os.path.isdir(lora_dir):
            yield "Active LoRA folder was not found."
            return
        names = module._scan_dir(lora_dir)
        total = len(names)
        prefs = _read_ui_settings()
        complete = miss_img = miss_vid = miss_gal = errors = 0
        todo, done = [], []
        yield f"Starting preview scan · 0/{total}"
        for i, name in enumerate(names, 1):
            try:
                status, miss = _bulk_status(lora_dir, name, prefs)
                miss_img += "image" in miss
                miss_vid += "video" in miss
                miss_gal += "gallery" in miss
                complete += not miss
                if miss:
                    todo.append(f"✗ {name}\n      missing: {', '.join(miss)}")
                else:
                    done.append(f"✓ {name}")
                yield f"[{i}/{total}] {name}\nStage: {'missing ' + ', '.join(miss) if miss else 'complete'}"
            except Exception as exc:
                errors += 1
                todo.append(f"! {name}\n      {_short_error(exc)}")
        yield (
            f"Scan completed · LoRAs: {total} · Complete: {complete} · Missing images: {miss_img} · "
            f"Missing videos: {miss_vid} · Missing gallery: {miss_gal} · Errors: {errors}\n\n"
            + "\n".join((todo + done)[:200])
        )
    except Exception as exc:
        yield "Scan failed: " + _short_error(exc)


def _download_all_stream(lora_dir):
    """For every LoRA with something missing: find its exact version (same lookup as the right-click
    re-download, hashing the file when needed) and add that version's media next to it."""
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
        prefs, token = _read_ui_settings(), _read_key()
        downloaded = updated = complete = unknown = errors = informed = 0
        lines = []
        yield f"Starting Download Missing · 0/{total}"
        for i, name in enumerate(names, 1):
            prefix = f"[{i}/{total}] {name}"
            try:
                if _override(lora_dir, name).get("ignore"):
                    yield f"{prefix}\nStage: skipped (you removed its previews)"
                    continue
                _status, missing = _bulk_status(lora_dir, name, prefs)
                no_source, no_info = _pending_info(lora_dir, name)
                if not (missing or no_source or no_info):
                    complete += 1
                    yield f"{prefix}\nStage: nothing missing"
                    continue
                yield f"{prefix}\nStage: looking up the exact version"
                model_id, version_id, how = yield from _run_threaded(
                    lambda report, nm=name: _resolve_version(module, nm, lora_dir, token, report),
                    wrap=lambda m, h=prefix: f"{h}\nStage: {m}",
                )
                if not version_id:
                    unknown += 1
                    lines.append(f"? {name}\n      skipped: Civitai does not recognise this file")
                    yield f"{prefix}\nResult: skipped, exact version unknown"
                    continue
                _status, missing = _bulk_status(lora_dir, name, prefs, version_id)
                notes, ok = [], True
                if missing:
                    ok, text, count = yield from _run_threaded(
                        lambda report, nm=name, pk=(model_id, version_id, how): _refresh_one_lora(
                            module, nm, lora_dir, report, mode="fill", resolved=pk),
                        wrap=lambda m, h=prefix: f"{h}\nStage: {m}",
                    )
                    downloaded += count
                    updated += bool(count)
                    notes.append(text)
                else:
                    complete += 1
                prepared, unmatched = yield from _run_threaded(
                    lambda report, nm=name, v=version_id: _prepare_info(lora_dir, nm, v, report),
                    wrap=lambda m, h=prefix: f"{h}\nStage: {m}",
                )
                informed += prepared
                if prepared:
                    notes.append(f"info saved for {prepared} preview(s)")
                if unmatched:
                    notes.append(f"{unmatched} preview(s) not found on this Civitai version, no info")
                if notes:
                    lines.append(f"{'✓' if ok else '!'} {name}\n      {'; '.join(notes)}")
                    yield f"{prefix}\nResult: {'; '.join(notes)}"
                time.sleep(0.2)
            except Exception as exc:
                errors += 1
                lines.append(f"! {name}\n      {_short_error(exc)}")
                yield f"{prefix}\nError: {_short_error(exc)}"
        yield (
            f"Download Missing finished · Scanned: {total} · Updated: {updated} · Downloaded files: {downloaded} · "
            f"Already complete: {complete} · Info saved: {informed} · Unknown version: {unknown} · Errors: {errors}\n\n"
            + "\n".join(lines[:200])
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
#lo_lora_list .lo-lora-thumb .civ-zoom{top:4px;left:4px;transform:none;width:22px;height:22px;line-height:22px;font-size:13px}
#lo_lora_list .lo-lora-item:hover .civ-nav{opacity:1}
#lo_lora_list .lo-lora-item.civ-multi{outline:2px solid #f59e0b;outline-offset:-2px}
#lo_lora_list .lo-lora-thumb .civ-nav:hover{background:rgba(0,0,0,.8)}
#lo_lora_list .lo-lora-thumb .civ-count{position:absolute;top:4px;right:6px;z-index:5;padding:0 6px;
 border-radius:8px;background:rgba(0,0,0,.55);color:#fff;font-size:11px;line-height:18px;pointer-events:none}
</style>"""

_THUMB_JS = r"""
() => {
  if (window.__civThumbNav) return;
  const strip = (u) => String(u || '').split('#')[0];
  const pathOf = (e) => (e.composedPath ? e.composedPath() : [e.target]);
  const findCls = (e, cls) => pathOf(e).find((n) => n && n.classList && n.classList.contains(cls));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const gradioRoot = () => {
    if (window.gradioApp) return window.gradioApp();
    const app = document.querySelector('gradio-app');
    return app ? (app.shadowRoot || app) : document;
  };
  const q = (sel) => gradioRoot().querySelector(sel) || document.querySelector(sel);
  const setInput = (id, value) => {
    const el = q('#' + id + ' textarea, #' + id + ' input');
    if (!el) return false;
    el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  };
  const getInput = (id) => {
    const el = q('#' + id + ' textarea, #' + id + ' input');
    return el ? (el.value || '') : '';
  };
  const clickEl = (id) => {
    const el = q('#' + id + ' button, button#' + id + ', #' + id);
    if (!el) return false;
    el.click();
    return true;
  };
  const listItems = () => Array.from(gradioRoot().querySelectorAll('#lo_lora_list .lo-lora-item'));
  const findItem = (name) => listItems().find((el) => (el.dataset.lora || '') === name) || null;
  const store = {
    get: (k) => { try { return window.localStorage.getItem(k); } catch (_) { return null; } },
    set: (k, v) => { try { window.localStorage.setItem(k, v); } catch (_) {} },
  };

  // ---- show one media item inside a list thumbnail ----
  const showMedia = (thumb, item) => {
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
  };

  window.__civThumbNav = function(btn, dir) {
    const thumb = btn.closest('.lo-lora-thumb');
    if (!thumb) return;
    let items = [];
    try { items = JSON.parse(thumb.dataset.civItems || '[]'); } catch (_) {}
    if (items.length < 2) return;
    let idx = parseInt(thumb.dataset.civIndex || '0', 10) || 0;
    idx = (idx + dir + items.length) % items.length;
    thumb.dataset.civIndex = String(idx);
    showMedia(thumb, items[idx]);
    const c = thumb.querySelector('.civ-count');
    if (c) c.textContent = (idx + 1) + ' / ' + items.length;
  };

  const NAV = "<button type='button' class='civ-nav {c}' draggable='false' title='{t}' " +
    "onclick='event.stopPropagation();event.preventDefault();{f}'>{l}</button>";
  const navBtn = (c, t, f, l) => NAV.replace('{c}', c).replace('{t}', t).replace('{f}', f).replace('{l}', l);
  const setCivUrl = (item, url) => { if (item && url) item.setAttribute('data-civ-url', url); };
  const refreshThumb = (item, items, hasDefault) => {
    if (!item) return;
    if (hasDefault) item.setAttribute('data-civ-default', '1'); else item.removeAttribute('data-civ-default');
    const thumb = item.querySelector('.lo-lora-thumb');
    if (!thumb || !items || !items.length) return;
    thumb.dataset.civItems = JSON.stringify(items);
    thumb.dataset.civIndex = '0';
    showMedia(thumb, items[0]);
    thumb.querySelectorAll('.civ-nav,.civ-count').forEach((n) => n.remove());
    let html = navBtn('civ-zoom', 'Enlarge (or double-click)', 'window.__civZoom&&window.__civZoom(this)', '&#10530;');
    if (items.length >= 2) {
      html = "<span class='civ-count'>1 / " + items.length + '</span>' + html +
        navBtn('civ-prev', 'Previous', 'window.__civThumbNav&&window.__civThumbNav(this,-1)', '&#8249;') +
        navBtn('civ-next', 'Next', 'window.__civThumbNav&&window.__civThumbNav(this,1)', '&#8250;');
    }
    thumb.insertAdjacentHTML('beforeend', html);
  };

  // ---- styles for menu / lightbox / toast / selection bar ----
  const css = document.createElement('style');
  css.textContent = [
    '.civ-menu{position:fixed;z-index:100000;max-height:calc(100vh - 8px);overflow-y:auto;min-width:210px;padding:4px;border-radius:8px;',
    'background:var(--background-fill-primary,#1f2937);color:var(--body-text-color,#f3f4f6);',
    'border:1px solid var(--border-color-primary,#4b5563);box-shadow:0 8px 24px rgba(0,0,0,.45);font-size:14px}',
    '.civ-menu button{display:block;width:100%;text-align:left;padding:7px 12px;border:0;border-radius:6px;',
    'background:transparent;color:inherit;cursor:pointer;font:inherit}',
    '.civ-menu button:hover:not([disabled]){background:var(--background-fill-secondary,#374151)}',
    '.civ-menu button[disabled]{opacity:.4;cursor:default}',
    '.civ-menu hr{border:0;border-top:1px solid var(--border-color-primary,#4b5563);margin:4px 0}',
    '.civ-toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:100002;padding:8px 16px;',
    'border-radius:8px;background:rgba(0,0,0,.85);color:#fff;font-size:13px}',
    '.civ-bar{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:100000;display:flex;gap:10px;',
    'align-items:center;padding:8px 14px;border-radius:10px;background:rgba(17,24,39,.96);color:#fff;font-size:14px;',
    'box-shadow:0 8px 24px rgba(0,0,0,.5)}',
    '.civ-bar button{padding:5px 12px;border:0;border-radius:6px;background:#f59e0b;color:#111;cursor:pointer;font:inherit;font-weight:600}',
    '.civ-bar .civ-bar-clear{background:rgba(255,255,255,.18);color:#fff;font-weight:400}',
    '.civ-lb{position:fixed;inset:0;z-index:100001;background:rgba(0,0,0,.88);display:flex;flex-direction:column}',
    '.civ-lb-bar{display:flex;align-items:center;gap:10px;padding:10px 14px;color:#fff;font-size:14px}',
    '.civ-lb-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '.civ-lb-btn{padding:5px 12px;border:0;border-radius:6px;background:rgba(255,255,255,.15);color:#fff;cursor:pointer;font:inherit}',
    '.civ-lb-btn:hover{background:rgba(255,255,255,.3)}',
    '.civ-lb-body{flex:1;min-height:0;display:flex}',
    '.civ-lb-info{width:340px;max-width:40vw;overflow-y:auto;padding:0 14px 24px;color:#fff;font-size:13px;line-height:1.5;overflow-wrap:anywhere}',
    '.civ-info-head{display:flex;justify-content:space-between;align-items:center;font-weight:600;margin:6px 0}',
    '.civ-info-text{white-space:pre-wrap;background:rgba(255,255,255,.08);border-radius:6px;padding:8px;margin-bottom:10px;user-select:text}',
    '.civ-info-note{opacity:.65;margin-top:10px}',
    '.civ-res{border:1px solid rgba(255,255,255,.18);border-radius:6px;padding:8px;margin-bottom:8px}',
    '.civ-res-type{opacity:.65;font-size:11px}',
    '.civ-res-name{display:block;margin:2px 0 4px;color:#fff}',
    'a.civ-res-name{color:#93c5fd;text-decoration:underline}',
    '.civ-res-state{margin-right:10px}',
    '.civ-lb-stage{flex:1;min-width:0;min-height:0;display:flex;align-items:center;justify-content:center;padding:0 64px 24px}',
    '.civ-lb-stage img,.civ-lb-stage video{max-width:100%;max-height:100%;object-fit:contain;border-radius:6px}',
    '.civ-lb-arrow{position:absolute;top:50%;transform:translateY(-50%);width:44px;height:44px;border:0;border-radius:50%;',
    'background:rgba(255,255,255,.18);color:#fff;font-size:28px;cursor:pointer}',
    '.civ-lb-arrow:hover{background:rgba(255,255,255,.35)}',
    '.civ-lb-prev{left:10px}.civ-lb-next{right:10px}',
    '.civ-lb-has-info .civ-lb-next{right:calc(min(340px,40vw) + 38px)}',
    '.civ-st-bar{display:flex;flex-direction:column;align-items:flex-start;gap:6px;margin-bottom:4px;font-size:13px}',
    '.civ-st-toggle{padding:2px 8px;border:1px solid var(--border-color-primary,#4b5563);border-radius:6px;',
    'background:transparent;color:inherit;cursor:pointer;font:inherit;white-space:nowrap}',
    '.civ-st-line{width:100%;min-width:0;direction:ltr;text-align:left}',
    '.civ-st-head{font-weight:600;margin-bottom:2px}',
    '.civ-st-row{display:grid;grid-template-columns:130px minmax(0,1fr);gap:8px;line-height:1.6}',
    '.civ-st-key{opacity:.65}',
    '.civ-st-val{overflow-wrap:anywhere}',
    '.civ-st-collapsed textarea{display:none!important}'
  ].join('');
  document.head.appendChild(css);

  const toast = (msg) => {
    const t = document.createElement('div');
    t.className = 'civ-toast'; t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(() => t.remove(), 2200);
  };
  const copyText = async (text) => {
    try { await navigator.clipboard.writeText(text); return true; } catch (_) {}
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (_) {}
    ta.remove();
    return ok;
  };
  const absUrl = (u) => { try { return new URL(strip(u), window.location.href).href; } catch (_) { return strip(u); } };
  const copyMedia = async (it) => {
    const url = absUrl(it.u);
    if (it.t === 'v') { toast((await copyText(url)) ? 'Video link copied' : 'Copy failed'); return; }
    try {
      const blob = await (await fetch(url)).blob();
      let png = blob;
      if (blob.type !== 'image/png') {
        const bmp = await createImageBitmap(blob);
        const c = document.createElement('canvas');
        c.width = bmp.width; c.height = bmp.height;
        c.getContext('2d').drawImage(bmp, 0, 0);
        png = await new Promise((res) => c.toBlob(res, 'image/png'));
      }
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': png })]);
      toast('Image copied');
    } catch (_) {
      toast((await copyText(url)) ? 'Image copy blocked, link copied instead' : 'Copy failed');
    }
  };
  const itemsOf = (item) => {
    const thumb = item.querySelector('.lo-lora-thumb');
    if (!thumb) return { items: [], index: 0 };
    let items = [];
    try { items = JSON.parse(thumb.dataset.civItems || '[]'); } catch (_) {}
    return { items, index: parseInt(thumb.dataset.civIndex || '0', 10) || 0 };
  };

  // ---- calls into Python (hidden textbox + hidden button) ----
  let nonce = 0;
  const waitResult = (id, timeoutMs, resolve) => {
    const t0 = Date.now();
    const tick = () => {
      let r = null;
      try { r = JSON.parse(getInput('civ_cmd_out') || 'null'); } catch (_) {}
      if (r && r.id === id) { resolve(r); return; }
      if (Date.now() - t0 > timeoutMs) { resolve(null); return; }
      setTimeout(tick, 250);
    };
    tick();
  };
  const civCall = (payload, timeoutMs) => new Promise((resolve) => {
    const id = Date.now() + '-' + (++nonce);
    payload.id = id;
    if (!setInput('civ_cmd', JSON.stringify(payload)) || !clickEl('civ_cmd_go')) { resolve(null); return; }
    waitResult(id, timeoutMs || 20000, resolve);
  });
  const setDefaultPreview = async (name, it) => {
    if (!it || !it.p) { toast('This preview cannot be set as default'); return; }
    const r = await civCall({ op: 'set_default', name, p: it.p });
    if (r && r.ok) { refreshThumb(findItem(name), r.items, true); toast('Default preview set'); }
    else toast((r && r.msg) || 'Could not save the default preview');
  };
  const resetDefaultPreview = async (name) => {
    const r = await civCall({ op: 'reset_default', name });
    if (r && r.ok) { refreshThumb(findItem(name), r.items, false); toast('Default preview reset'); }
    else toast((r && r.msg) || 'Could not reset the default preview');
  };
  const refreshPreviews = async (name) => {
    if (!window.confirm('Replace the previews of this LoRA with the ones Civitai shows for its exact version?\n\nCurrent .preview files are moved to a backup folder, not deleted.')) return;
    toast('Refreshing previews from Civitai\u2026 (large LoRAs may take a while to hash)');
    const r = await civCall({ op: 'refresh', name }, 900000);
    if (r && r.ok) setCivUrl(findItem(name), r.civ_url);
    if (r && r.ok) { refreshThumb(findItem(name), r.items, false); toast(r.msg || 'Previews replaced'); }
    else toast((r && r.msg) || 'Refresh failed or timed out');
  };
  // result of an action that changes which previews / link a LoRA has
  const applyChange = (name, r) => {
    const item = findItem(name);
    if (!item) return;
    if (r.civ_url) item.setAttribute('data-civ-url', r.civ_url); else item.removeAttribute('data-civ-url');
    if (r.manual) item.setAttribute('data-civ-manual', '1'); else item.removeAttribute('data-civ-manual');
    const thumb = item.querySelector('.lo-lora-thumb');
    if (r.items && r.items.length) refreshThumb(item, r.items, false);
    else if (thumb && r.placeholder) {
      showMedia(thumb, { t: 'i', u: r.placeholder });
      thumb.dataset.civItems = '[]';
      thumb.querySelectorAll('.civ-nav,.civ-count').forEach((n) => n.remove());
    }
  };
  const runChange = async (name, payload, failText) => {
    const r = await civCall(Object.assign({ name }, payload), 900000);
    if (r && r.ok) { applyChange(name, r); toast(r.msg || 'Done'); }
    else toast((r && r.msg) || failText);
  };
  const setCivitaiLink = (name) => {
    const link = window.prompt('Paste the Civitai page link of the correct version for:\n' + name +
      '\n\nCurrent .preview files are moved to a backup folder.', '');
    if (!link) return;
    toast('Getting previews from that link\u2026');
    runChange(name, { op: 'set_link', link }, 'Could not use that link');
  };
  const removePreviews = (name) => {
    if (!window.confirm('Remove the previews of this LoRA and stop using its current Civitai link?\n\n' + name +
      '\n\nThe files are moved to a backup folder, not deleted.')) return;
    runChange(name, { op: 'remove_previews' }, 'Could not remove the previews');
  };
  const openFolder = async (name) => {
    const r = await civCall({ op: 'open_folder', name }, 20000);
    if (!r || !r.ok) toast((r && r.msg) || 'Could not open the folder');
  };
  const addPreview = (name) => {
    // Gradio's UploadButton renders its hidden <input type=file> as the SIBLING of the button that
    // carries the elem_id, so look inside, next to it, and finally click the button itself.
    const host = q('#civ_upload');
    const isFile = (n) => n && n.matches && n.matches('input[type=file]');
    const input = host && (host.querySelector('input[type=file]') ||
      [host.previousElementSibling, host.nextElementSibling].find(isFile) ||
      (host.tagName === 'BUTTON' ? host : host.querySelector('button')));
    if (!input) { toast('Upload control is not available (civ_upload not found)'); return; }
    const id = Date.now() + '-' + (++nonce);
    if (!setInput('civ_target', id + '|' + name)) { toast('Upload control is not available (civ_target not found)'); return; }
    input.click();
    waitResult(id, 180000, (r) => {
      if (r && r.ok) { refreshThumb(findItem(name), r.items, !!r.has_default); toast('Added ' + r.added + ' preview file(s)'); }
      else if (r) toast(r.msg || 'Could not add the preview');
    });
  };

  // ---- after Check Previews / Download Missing: update the list thumbnails without a page reload ----
  window.__civRefreshAll = async () => {
    const names = listItems().map((el) => el.dataset.lora || '').filter(Boolean);
    for (let i = 0; i < names.length; i += 100) {
      const r = await civCall({ op: 'list', names: names.slice(i, i + 100) }, 120000);
      if (!r || !r.ok) { toast('Could not refresh the previews'); return; }
      Object.keys(r.loras).forEach((n) => {
        refreshThumb(findItem(n), r.loras[n].items, r.loras[n].has_default);
        setCivUrl(findItem(n), r.loras[n].civ_url);
      });
    }
  };

  // ---- lightbox ----
  let lb = null;
  const closeLb = () => {
    if (!lb) return;
    document.removeEventListener('keydown', lb.key, true);
    lb.el.remove(); lb = null;
  };
  const openLb = (items, index, title, civUrl, name) => {
    closeLb();
    if (!items.length) return;
    const el = document.createElement('div');
    el.className = 'civ-lb';
    el.innerHTML = '<div class="civ-lb-bar"><span class="civ-lb-title"></span><span class="civ-lb-count"></span>' +
      '<button type="button" class="civ-lb-btn civ-lb-infobtn"></button>' +
      '<button type="button" class="civ-lb-btn civ-lb-default">\u2605 Set as default</button>' +
      '<button type="button" class="civ-lb-btn civ-lb-open">Open on Civitai</button>' +
      '<button type="button" class="civ-lb-btn civ-lb-close">\u2715</button></div>' +
      '<div class="civ-lb-body"><div class="civ-lb-stage"></div><div class="civ-lb-info"></div></div>' +
      '<button type="button" class="civ-lb-arrow civ-lb-prev">\u2039</button>' +
      '<button type="button" class="civ-lb-arrow civ-lb-next">\u203A</button>';
    el.querySelector('.civ-lb-title').textContent = title || '';
    const stage = el.querySelector('.civ-lb-stage');
    let idx = Math.min(Math.max(index, 0), items.length - 1);
    const defBtn = el.querySelector('.civ-lb-default');
    const render = () => {
      stage.innerHTML = '';
      const it = items[idx];
      let m;
      if (it.t === 'v') {
        m = document.createElement('video');
        m.controls = true; m.loop = true; m.playsInline = true;
        const vol = parseFloat(store.get('civ_lb_volume'));
        m.volume = isNaN(vol) ? 1 : Math.min(1, Math.max(0, vol));
        m.muted = store.get('civ_lb_muted') === '1';
        m.addEventListener('volumechange', () => {
          store.set('civ_lb_volume', String(m.volume));
          store.set('civ_lb_muted', m.muted ? '1' : '0');
        });
        m.autoplay = true;
        m.src = strip(it.u);
      } else { m = document.createElement('img'); m.src = strip(it.u); }
      stage.appendChild(m);
      el.querySelector('.civ-lb-count').textContent = (idx + 1) + ' / ' + items.length;
      defBtn.style.display = (name && it.p) ? '' : 'none';
      renderInfo();
    };
    const infoBtn = el.querySelector('.civ-lb-infobtn');
    const panel = el.querySelector('.civ-lb-info');
    const infoCache = new Map();
    const add = (tag, cls, text) => {
      const n = document.createElement(tag);
      n.className = cls; n.textContent = text;
      panel.appendChild(n);
      return n;
    };
    const section = (title, text) => {
      if (!text) return;
      const head = add('div', 'civ-info-head', title);
      const copy = document.createElement('button');
      copy.type = 'button'; copy.className = 'civ-lb-btn'; copy.textContent = 'Copy';
      copy.onclick = async () => toast((await copyText(text)) ? title + ' copied' : 'Copy failed');
      head.appendChild(copy);
      add('div', 'civ-info-text', text).dir = 'auto';
    };
    const addResource = (it, res) => {
      const box = add('div', 'civ-res', '');
      const part = (tag, cls, text) => {
        const n = document.createElement(tag);
        n.className = cls; n.textContent = text; box.appendChild(n);
        return n;
      };
      const weight = (res.weight === null || res.weight === undefined) ? '' : ' \u00b7 weight ' + res.weight;
      part('div', 'civ-res-type', (res.type || 'resource').toUpperCase() + weight + (res.base ? ' \u00b7 ' + res.base : ''));
      const link = part(res.url ? 'a' : 'div', 'civ-res-name', res.name);
      if (res.url) { link.href = res.url; link.target = '_blank'; link.rel = 'noopener'; }
      if (!res.lora) return;
      part('span', 'civ-res-state', res.have ? '\u2611 In your folder' : '\u2610 Not in this folder');
      if (res.have || !res.versionId) return;
      const btn = part('button', 'civ-lb-btn', res.busy ? 'Downloading\u2026' : 'Download');
      btn.type = 'button'; btn.disabled = !!res.busy;
      btn.onclick = async () => {
        if (!window.confirm('Download this LoRA into the current LoRA folder?\n\n' + res.file + ' (' + res.sizeMB +
          ' MB)\nBase model: ' + (res.base || 'unknown') + '\nMake sure it matches the model you are using.')) return;
        res.busy = true; renderInfo();
        toast('Download started, see Civitai Preview Status');
        const r = await civCall({ op: 'get_resource', name, p: it.p, versionId: res.versionId }, 3600000);
        res.busy = false;
        if (r && r.ok) { res.have = true; toast(r.msg + '. Refresh the LoRA list to see it.'); }
        else toast((r && r.msg) || 'Download failed or timed out');
        if (lb && lb.el === el) renderInfo();
      };
    };
    const renderInfo = async () => {
      const it = items[idx];
      const shown = store.get('civ_lb_info') !== '0';
      infoBtn.style.display = (name && it.p) ? '' : 'none';
      infoBtn.textContent = shown ? '\u24D8 Hide info' : '\u24D8 Show info';
      panel.style.display = (shown && name && it.p) ? '' : 'none';
      el.classList.toggle('civ-lb-has-info', shown && !!name && !!it.p);
      if (!shown || !name || !it.p) return;
      let r = infoCache.get(it.p);
      if (!r) {
        panel.textContent = 'Loading\u2026';
        r = await civCall({ op: 'info', name, p: it.p }, 60000);
        if (r && r.ok) infoCache.set(it.p, r);
        if (items[idx] !== it) return;     // moved on while loading
      }
      panel.textContent = '';
      if (!r || !r.ok) { add('div', 'civ-info-note', (r && r.msg) || 'Could not read the info'); return; }
      section('Prompt', r.prompt);
      section('Negative prompt', r.negative);
      (r.fields || []).filter((f) => !(r.resources && f[0] === 'Resources')).forEach((f) => add('div', 'civ-info-field', f[0] + ': ' + f[1]));
      if (r.resources) add('div', 'civ-info-head', 'Used resources');
      (r.resources || []).forEach((res) => addResource(it, res));
      if (r.res_error) add('div', 'civ-info-note', 'Could not load the resources: ' + r.res_error);
      add('div', 'civ-info-note', 'Source: ' + r.source);
    };
    infoBtn.onclick = () => {
      store.set('civ_lb_info', store.get('civ_lb_info') === '0' ? '1' : '0');
      renderInfo();
    };
    const step = (d) => { if (items.length > 1) { idx = (idx + d + items.length) % items.length; render(); } };
    el.querySelector('.civ-lb-prev').onclick = (e) => { e.stopPropagation(); step(-1); };
    el.querySelector('.civ-lb-next').onclick = (e) => { e.stopPropagation(); step(1); };
    el.querySelector('.civ-lb-close').onclick = closeLb;
    defBtn.onclick = () => setDefaultPreview(name, items[idx]);
    const openBtn = el.querySelector('.civ-lb-open');
    if (civUrl) openBtn.onclick = () => window.open(civUrl, '_blank', 'noopener'); else openBtn.style.display = 'none';
    if (items.length < 2) { el.querySelector('.civ-lb-prev').style.display = 'none'; el.querySelector('.civ-lb-next').style.display = 'none'; }
    el.addEventListener('click', (e) => { if (e.target === el || e.target === stage) closeLb(); });
    const key = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeLb(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); step(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); step(1); }
    };
    document.addEventListener('keydown', key, true);
    document.body.appendChild(el);
    lb = { el, key };
    render();
  };
  const zoomItem = (item) => {
    const { items, index } = itemsOf(item);
    openLb(items, index, item.dataset.lora || '', item.dataset.civUrl || '', item.dataset.lora || '');
  };
  window.__civZoom = function(btn) {
    const item = btn.closest('.lo-lora-item');
    if (item) zoomItem(item);
  };

  // ---- right-click menu on a LoRA entry ----
  let menu = null;
  const closeMenu = () => { if (menu) { menu.remove(); menu = null; } };
  const showMenu = (x, y, item) => {
    closeMenu();
    const name = item.dataset.lora || '';
    const civ = item.dataset.civUrl || '';
    const trig = item.dataset.civTrigger || '';
    const { items, index } = itemsOf(item);
    const shown = items[index] || null;
    const entries = [
      ['Open on Civitai', !!civ, () => window.open(civ, '_blank', 'noopener')],
      ['Enlarge preview', items.length > 0, () => zoomItem(item)],
      ['Copy trigger words', !!trig, async () => { toast((await copyText(trig)) ? 'Trigger words copied' : 'Copy failed'); }],
      null,
      [shown && shown.t === 'v' ? 'Open video in new tab' : 'Open image in new tab', !!shown, () => window.open(absUrl(shown.u), '_blank', 'noopener')],
      [shown && shown.t === 'v' ? 'Copy video link' : 'Copy image', !!shown, () => copyMedia(shown)],
      null,
      ['Add preview\u2026', true, () => addPreview(name)],
      ['Re-download previews from Civitai\u2026', true, () => refreshPreviews(name)],
      ['Set Civitai link\u2026', true, () => setCivitaiLink(name)],
      ['Remove wrong previews\u2026', true, () => removePreviews(name)],
      ['Clear manual choice', item.dataset.civManual === '1', () => runChange(name, { op: 'clear_link' }, 'Could not clear it')],
      ['Set shown preview as default', !!(shown && shown.p), () => setDefaultPreview(name, shown)],
      ['Reset default preview', item.dataset.civDefault === '1', () => resetDefaultPreview(name)],
      null,
      ['Open folder', true, () => openFolder(name)],
    ];
    const m = document.createElement('div');
    m.className = 'civ-menu';
    entries.forEach((entry) => {
      if (!entry) { m.appendChild(document.createElement('hr')); return; }
      const [label, enabled, fn] = entry;
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = label; b.disabled = !enabled;
      b.onclick = (e) => { e.stopPropagation(); closeMenu(); fn(); };
      m.appendChild(b);
    });
    document.body.appendChild(m);
    const r = m.getBoundingClientRect();
    m.style.left = Math.max(4, Math.min(x, window.innerWidth - r.width - 6)) + 'px';
    m.style.top = Math.max(4, Math.min(y, window.innerHeight - r.height - 6)) + 'px';
    menu = m;
  };
  // Capture phase on window: inside the LoRA list we take the event first and stop it, so other
  // plugins' image menus (e.g. ImageSuite) don't open on top of ours. Outside the list we do nothing.
  window.addEventListener('contextmenu', (e) => {
    const item = findCls(e, 'lo-lora-item');
    if (!item || !item.closest('#lo_lora_list')) { closeMenu(); return; }
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
    showMenu(e.clientX, e.clientY, item);
  }, true);
  document.addEventListener('click', closeMenu);
  document.addEventListener('scroll', (e) => { if (e.target !== menu) closeMenu(); }, true);
  window.addEventListener('resize', closeMenu);

  // ---- double-click on a thumbnail = enlarge ----
  document.addEventListener('dblclick', (e) => {
    if (findCls(e, 'civ-nav')) return;
    const thumb = findCls(e, 'lo-lora-thumb');
    if (!thumb || !thumb.dataset.civItems) return;
    const item = thumb.closest('.lo-lora-item');
    if (item) zoomItem(item);
  });

  // ---- Ctrl+click multi-select, then "Activate" runs the plugin's own Activate for each ----
  const multi = new Set();
  let bar = null;
  const barText = (t) => { if (bar) bar.querySelector('.civ-bar-text').textContent = t; };
  const updateBar = () => {
    if (multi.size < 1) { if (bar) { bar.remove(); bar = null; } return; }
    if (!bar) {
      bar = document.createElement('div');
      bar.className = 'civ-bar';
      bar.innerHTML = '<span class="civ-bar-text"></span>' +
        '<button type="button" class="civ-bar-go">\u26A1 Activate selected</button>' +
        '<button type="button" class="civ-bar-clear">Clear</button>';
      bar.querySelector('.civ-bar-go').onclick = () => runBatch();
      bar.querySelector('.civ-bar-clear').onclick = () => { multi.clear(); reapplyMulti(); };
      document.body.appendChild(bar);
    }
    barText(multi.size + ' LoRAs selected (Ctrl+click to add / remove)');
  };
  const reapplyMulti = () => {
    listItems().forEach((el) => el.classList.toggle('civ-multi', multi.has(el.dataset.lora || '')));
    updateBar();
  };
  const useBtnEl = () => {
    const el = q('#lo_btn_use');
    return el ? (el.tagName === 'BUTTON' ? el : (el.querySelector('button') || el)) : null;
  };
  const isEnabled = (b) => !!b && !b.disabled && b.getAttribute('aria-disabled') !== 'true';
  const waitFor = async (cond, ms) => {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) { if (cond()) return true; await sleep(80); }
    return false;
  };
  let running = false;
  const runBatch = async () => {
    if (running || !multi.size) return;
    running = true; window.__civBatch = true;
    const names = Array.from(multi);
    let done = 0, skipped = 0;
    try {
      for (let i = 0; i < names.length; i++) {
        barText('Activating ' + (i + 1) + ' / ' + names.length + '\u2026');
        if (!window.__loSelectLora) break;
        window.__loSelectLora(names[i]);
        await sleep(150);
        const ready = await waitFor(() => isEnabled(useBtnEl()), 2000);
        if (!ready) { skipped++; continue; }          // button stays disabled = already active
        useBtnEl().click();
        await waitFor(() => !isEnabled(useBtnEl()), 6000);
        await sleep(150);
        done++;
      }
    } finally {
      window.__civBatch = false; running = false;
      multi.clear(); reapplyMulti();
      toast('Activated ' + done + (skipped ? ', ' + skipped + ' already active' : ''));
    }
  };
  document.addEventListener('click', (e) => {
    if (window.__civBatch) return;
    const useBtn = pathOf(e).find((n) => n && n.id === 'lo_btn_use');
    if (useBtn && multi.size >= 1) {
      e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
      runBatch();
      return;
    }
    const item = findCls(e, 'lo-lora-item');
    if (!item || !item.closest('#lo_lora_list') || findCls(e, 'civ-nav')) return;
    const name = item.dataset.lora || '';
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
      closeMenu();
      if (!multi.size) {
        const cur = listItems().find((el) => el.classList.contains('is-selected'));
        if (cur && cur !== item) multi.add(cur.dataset.lora || '');
      }
      if (multi.has(name)) multi.delete(name); else multi.add(name);
      reapplyMulti();
      return;
    }
    if (multi.size) { multi.clear(); reapplyMulti(); }   // a plain click selects normally and clears the group
  }, true);
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || lb) return;
    if (menu) { closeMenu(); return; }
    if (multi.size && !running) { multi.clear(); reapplyMulti(); }
  });
  let obsTimer = null;
  new MutationObserver(() => {
    if (!multi.size) return;
    clearTimeout(obsTimer);
    obsTimer = setTimeout(reapplyMulti, 120);
  }).observe(gradioRoot(), { childList: true, subtree: true });

  // ---- collapsible "Civitai Preview Status": collapsed = one line with the latest state ----
  const ST_KEY = 'civ_status_collapsed';
  // [{ k: label, v: value }] for the compact view; an entry without k is a heading
  const statusRows = (text) => {
    const raw = String(text || '');
    const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean);
    if (!lines.length) return [];
    const run = lines[0].match(/^\[(\d+\/\d+)\] (.*)$/);
    if (run) {
      const rows = [{ k: 'Progress', v: run[1] }, { k: 'LoRA', v: run[2] }];
      const step = (lines[1] || '').match(/^(Stage|Result|Error): (.*)$/);
      if (step) rows.push({ k: step[1], v: step[2] });
      return rows;
    }
    if (/^(Scan completed|Download Missing finished|Re-download finished|Re-download failed|LoRA download finished|LoRA download failed|Set link finished|Set link failed)/.test(lines[0])) {
      const parts = lines[0].split(' \u00b7 ');
      return [{ v: (/failed$/.test(parts[0]) ? '\u2717 ' : '\u2713 ') + parts[0] }].concat(parts.slice(1).map((p) => {
        const at = p.indexOf(': ');
        return { k: p.slice(0, at), v: p.slice(at + 2) };
      }));
    }
    return [{ v: lines[0] }];
  };
  const renderRows = (box, text) => {
    if (box.__civText === text) return;
    box.__civText = text;
    box.textContent = '';
    statusRows(text).forEach((row) => {
      const el = document.createElement('div');
      el.className = row.k ? 'civ-st-row' : 'civ-st-head';
      if (row.k) {
        const key = document.createElement('span'); key.className = 'civ-st-key'; key.textContent = row.k;
        const val = document.createElement('span'); val.className = 'civ-st-val'; val.textContent = row.v;
        val.title = row.v;
        el.append(key, val);
      } else el.textContent = row.v;
      box.appendChild(el);
    });
  };
  const stTick = () => {
    const wrap = q('#lo_civitai_download_status');
    const ta = wrap && wrap.querySelector('textarea');
    if (!ta) return;
    let bar = wrap.querySelector('.civ-st-bar');
    if (!bar) {
      bar = document.createElement('div');
      bar.className = 'civ-st-bar';
      bar.innerHTML = '<button type="button" class="civ-st-toggle"></button><div class="civ-st-line"></div>';
      wrap.insertBefore(bar, wrap.firstChild);
      bar.querySelector('.civ-st-toggle').addEventListener('click', (e) => {
        e.preventDefault(); e.stopPropagation();
        store.set(ST_KEY, store.get(ST_KEY) === '0' ? '1' : '0');
        stTick();
      });
    }
    const collapsed = store.get(ST_KEY) !== '0';
    wrap.classList.toggle('civ-st-collapsed', collapsed);
    bar.querySelector('.civ-st-toggle').textContent = collapsed ? '\u25B8 Show full status' : '\u25BE Hide full status';
    renderRows(bar.querySelector('.civ-st-line'), collapsed ? ta.value : '');
  };
  setInterval(stTick, 500);
}
"""


_DEFAULT_PREVIEWS_PATH = _STATE_DIR / "civitai_default_previews.json"


def _default_key(lora_dir: str, name: str) -> str:
    return os.path.normcase(os.path.abspath(lora_dir)) + "|" + name


def _get_default_preview(lora_dir: str, name: str) -> str:
    """Absolute path of the preview the user picked as this LoRA's default ('' if none / gone)."""
    data = _load_json(_DEFAULT_PREVIEWS_PATH, {})
    path = str(data.get(_default_key(lora_dir, name)) or "") if isinstance(data, dict) else ""
    return path if path and os.path.isfile(path) else ""


def _store_default_preview(lora_dir: str, name: str, path: str) -> None:
    data = dict(_load_json(_DEFAULT_PREVIEWS_PATH, {}) or {})
    if path:
        data[_default_key(lora_dir, name)] = path
    else:
        data.pop(_default_key(lora_dir, name), None)
    _save_json(_DEFAULT_PREVIEWS_PATH, data)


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
            out.append({"t": kind, "u": url, "p": str(path)})
    chosen = _get_default_preview(lora_dir, name)
    if chosen:
        pos = next((i for i, m in enumerate(out) if m.get("p") == chosen), -1)
        if pos > 0:
            out.insert(0, out.pop(pos))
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


def _info_data(lora_dir: str, name: str) -> dict:
    stem = os.path.splitext(os.path.basename(name))[0]
    for dirpath in _sidecar_dirs(lora_dir, name):
        data = _load_json(Path(dirpath) / (stem + ".civitai.info"), {})
        if isinstance(data, dict) and data:
            return data
    return {}


def _civitai_link(module, name: str, lora_dir: str, meta_cache: dict) -> str:
    """Page of the exact version: manual link, hash result, .civitai.info; else the model page."""
    chosen = _override(lora_dir, name)
    if chosen:
        return "" if chosen.get("ignore") else \
            f"https://civitai.com/models/{chosen['model']}?modelVersionId={chosen['version']}"
    entry, _stat, _fp = _hash_cache_entry(Path(lora_dir) / name)
    info = _info_data(lora_dir, name)
    for model, version in (((entry or {}).get("modelId"), (entry or {}).get("versionId")),
                           (info.get("modelId"), info.get("id"))):
        model, version = str(model or ""), str(version or "")
        if model.isdigit() and version.isdigit():
            return f"https://civitai.com/models/{model}?modelVersionId={version}"
    model_id, _how = _known_model_id(module, name, lora_dir, meta_cache)
    return f"https://civitai.com/models/{model_id}" if model_id.isdigit() else ""


def _item_context_attrs(module, name: str, lora_dir: str, meta_cache: dict, data) -> str:
    """data-civ-url / data-civ-trigger on the LoRA entry, used by the right-click menu."""
    info = _info_data(lora_dir, name)
    url = _civitai_link(module, name, lora_dir, meta_cache)
    trigger = ""
    try:                                # exactly what the Metadata panel shows (Organizer field, else LoRA Manager trainedWords)
        eff = getattr(module, "_effective_trigger_words", None)
        if callable(eff):
            trigger = str(eff(name, lora_dir, data if isinstance(data, dict) else None, meta_cache) or "").strip()
    except Exception:
        trigger = ""
    if not trigger:
        words = info.get("trainedWords")
        if isinstance(words, list):
            trigger = ", ".join(str(w).strip() for w in words if str(w).strip())
    attrs = ""
    if url:
        attrs += f" data-civ-url='{html_lib.escape(url, quote=True)}'"
    if trigger:
        attrs += f" data-civ-trigger='{html_lib.escape(trigger, quote=True)}'"
    if _get_default_preview(lora_dir, name):
        attrs += " data-civ-default='1'"
    if _override(lora_dir, name):
        attrs += " data-civ-manual='1'"
    return attrs


_NAV_BTN = ("<button type='button' class='civ-nav {cls}' draggable='false' title='{title}' "
            "onclick='event.stopPropagation();event.preventDefault();{call}'>{label}</button>")


def _add_thumb_arrows(module, html: str, lora_dir: str, data=None) -> str:
    if not isinstance(html, str) or "lo-lora-item" not in html or not lora_dir:
        return html
    meta_cache: dict = {}
    default_fn = getattr(module, "_default_thumbnail_url", None)
    try:
        default_url = default_fn() if callable(default_fn) else ""
    except Exception:
        default_url = ""
    parts = re.split(r"(?=<div class='lo-lora-item)", html)
    changed = False
    for idx, seg in enumerate(parts):
        match = _ITEM_RE.match(seg)
        if not match:
            continue
        name = html_lib.unescape(match.group(1))
        try:
            attrs = _item_context_attrs(module, name, lora_dir, meta_cache, data)
        except Exception:
            attrs = ""
        if attrs:
            seg = seg[:match.end()] + attrs + seg[match.end():]
            parts[idx] = seg
            changed = True
        if _THUMB_OPEN not in seg:
            continue
        try:
            media = _civ_media_for(module, name, lora_dir, meta_cache)
        except Exception:
            continue
        start = seg.index(_THUMB_OPEN)
        end = seg.find("</div>", start + len(_THUMB_OPEN))
        if end < 0:
            continue
        inner = seg[start + len(_THUMB_OPEN):end]
        src = _SRC_RE.search(inner)
        current = html_lib.unescape(src.group(1)).split("#")[0] if src else ""
        chosen = _get_default_preview(lora_dir, name)
        forced = bool(chosen and media and media[0].get("p") == chosen)
        if forced or not current or (default_url and current == default_url):
            # user-chosen default preview, or the list shows the blank placeholder: show the real media
            items = list(media)
            if items:
                inner = _thumb_tag(items[0])
            if forced and current and current != default_url and all(m["u"] != current for m in items):
                items.append({"t": "v" if re.search(r"\.mp4$", current, re.I) else "i", "u": current})
        else:
            # the thumbnail's own file keeps its path ("p"), otherwise its generation info cannot be found
            same = next((m for m in media if m["u"] == current), None)
            items = [same or {"t": "v" if re.search(r"\.mp4$", current, re.I) else "i", "u": current}]
            items += [m for m in media if m["u"] != current]
        if not items:
            continue
        attr = html_lib.escape(json.dumps(items, separators=(",", ":")), quote=True)
        opener = f"<div class='lo-lora-thumb' data-civ-items='{attr}' data-civ-index='0'>"
        controls = _NAV_BTN.format(cls="civ-zoom", title="Enlarge (or double-click)", label="&#10530;",
                                   call="window.__civZoom&&window.__civZoom(this)")
        if len(items) >= 2:
            controls = (
                f"<span class='civ-count'>1 / {len(items)}</span>" + controls
                + _NAV_BTN.format(cls="civ-prev", title="Previous", label="&#8249;",
                                  call="window.__civThumbNav&&window.__civThumbNav(this,-1)")
                + _NAV_BTN.format(cls="civ-next", title="Next", label="&#8250;",
                                  call="window.__civThumbNav&&window.__civThumbNav(this,1)")
            )
        parts[idx] = seg[:start] + opener + inner + controls + seg[end:]
        changed = True
    result = "".join(parts) if changed else html
    stripped = result.rstrip()
    if stripped.endswith("</div>"):
        return stripped[:-6] + _THUMB_CSS + "</div>"
    return result + _THUMB_CSS


# --------------------------------------------------------------------------
# commands from the right-click menu / lightbox (hidden textbox + hidden button)
# --------------------------------------------------------------------------
_UPLOAD_KINDS = {".jpg": "i", ".jpeg": "i", ".png": "i", ".webp": "i", ".gif": "i", ".mp4": "v", ".webm": "v"}


def _validated_lora(self, state_value, name: str):
    lora_dir = _current_lora_dir(self, state_value)
    if not lora_dir or not name:
        return "", ""
    root = os.path.abspath(lora_dir)
    full = os.path.abspath(os.path.join(root, name))
    if not full.startswith(root + os.sep) or not os.path.isfile(full):
        return "", ""
    return lora_dir, full


def _file_sha256(path: Path, progress=None) -> str:
    """SHA256 of a LoRA file, reusing (and filling) the on-disk hash cache."""
    entry, stat, fingerprint = _hash_cache_entry(path)
    sha256 = str((entry or {}).get("sha256") or "")
    if sha256 or stat is None:
        return sha256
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
    cache = dict(_load_json(_HASH_LOOKUP_PATH, {}) or {})
    old = dict(cache.get(str(path.resolve())) or {})
    old.update({"fingerprint": fingerprint, "sha256": sha256})
    cache[str(path.resolve())] = old
    _save_json(_HASH_LOOKUP_PATH, cache)
    return sha256


def _cached_sha256(path: Path) -> str:
    entry, _stat, _fp = _hash_cache_entry(path)
    return str((entry or {}).get("sha256") or "")


def _hash_cache_store(path: Path, **fields) -> None:
    entry, stat, fingerprint = _hash_cache_entry(path)
    if stat is None:
        return
    base = dict(entry) if entry else {}
    base.update(fields)
    base["fingerprint"] = fingerprint
    cache = dict(_load_json(_HASH_LOOKUP_PATH, {}) or {})
    cache[str(path.resolve())] = base
    _save_json(_HASH_LOOKUP_PATH, cache)


def _cached_version_id(lora_dir: str, name: str, model_id: str = "") -> str:
    """Version id from files only (.civitai.info, then the hash cache). No hashing, no network."""
    chosen = _override(lora_dir, name)
    if chosen:
        return str(chosen.get("version") or "")
    info = _info_data(lora_dir, name)
    version, info_model = str(info.get("id") or "").strip(), str(info.get("modelId") or "").strip()
    if version.isdigit() and info_model.isdigit() and (not model_id or info_model == model_id):
        return version
    entry, _stat, _fp = _hash_cache_entry(Path(lora_dir) / name)
    version, cached_model = str((entry or {}).get("versionId") or ""), str((entry or {}).get("modelId") or "")
    if version.isdigit() and (not model_id or not cached_model or cached_model == model_id):
        return version
    return ""


def _resolve_version(module, name: str, lora_dir: str, token: str, progress=None,
                     allow_hash: bool = True) -> tuple[str, str, str]:
    """(model_id, version_id, how) for the exact LoRA file.

    .civitai.info (version JSON written by other tools) and the hash cache first; otherwise the file's
    SHA256 is looked up on Civitai (which also corrects a wrong modelId in the metadata).
    allow_hash=False never hashes a file that has no cached SHA256 (used by the bulk download).
    """
    chosen = _override(lora_dir, name)
    if chosen:
        if chosen.get("ignore"):
            return "", "", "ignored by you"
        return chosen["model"], chosen["version"], "manual link"
    known_id, _how = _known_model_id(module, name, lora_dir, {})
    path = Path(lora_dir) / name
    info = _info_data(lora_dir, name)
    version, info_model = str(info.get("id") or "").strip(), str(info.get("modelId") or "").strip()
    if version.isdigit() and info_model.isdigit() and (not known_id or info_model == known_id):
        return info_model, version, ".civitai.info"
    entry, _stat, _fp = _hash_cache_entry(path)
    version, cached_model = str((entry or {}).get("versionId") or ""), str((entry or {}).get("modelId") or "")
    if version.isdigit() and cached_model.isdigit():
        return cached_model, version, "SHA256 (cached)"
    try:
        sha256 = _file_sha256(path, progress) if allow_hash else _cached_sha256(path)
        if sha256:
            if progress:
                progress("asking Civitai by hash")
            result = _request_json(f"{API_ROOT}/model-versions/by-hash/{sha256}", token=token,
                                   timeout=30, max_bytes=4 * 1024 * 1024)
            version = str(result.get("id") or "").strip() if isinstance(result, dict) else ""
            model_id = str(result.get("modelId") or "").strip() if isinstance(result, dict) else ""
            if version.isdigit() and model_id.isdigit():
                _hash_cache_store(path, sha256=sha256, modelId=model_id, versionId=version,
                                  status="resolved by SHA256", checked=time.time())
                return model_id, version, "SHA256"
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    except OSError:
        pass
    return known_id, "", "model only (file hash not found on Civitai)"


def _refresh_media_items(model_id: str, version_id: str, token: str, limit: int, per_kind: int, kinds: set) -> list[dict]:
    """Media Civitai shows for this version (page order): at most `limit` items, `per_kind` per type."""
    if version_id:
        raw = _version_media_cached(version_id, token)
    else:
        raw = []
        try:
            raw = _api_items(model_id, "", token, max_items=limit * 3)
        except Exception:
            raw = []
        if not raw:
            raw = _api_version_items(model_id, token)
    chosen, seen = [], set()
    count = {"image": 0, "video": 0}
    for item in raw if isinstance(raw, list) else []:
        if len(chosen) >= limit:
            break
        url = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
        kind = _media_kind(item) if url else ""
        if kind not in kinds or not url.startswith("https://") or url in seen or count[kind] >= per_kind:
            continue
        seen.add(url)
        count[kind] += 1
        chosen.append({"url": url, "kind": kind})
    return chosen


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _refresh_one_lora(module, name: str, lora_dir: str, progress=None, mode: str = "replace",
                      resolved: tuple | None = None) -> tuple[bool, str, int]:
    """Write the Civitai media of this LoRA's exact version next to it as <stem>.preview[.N].<ext>.

    mode="replace": swap the existing .preview.* files for the version's media (old files are moved to
                    ~/.wan2gp/preview_backups, and only after at least one new file arrived).
    mode="fill":    keep everything, add only what is missing (image / video / gallery), skipping files
                    that are byte-identical to an existing one.
    Returns (ok, text, files_added).
    """
    import shutil
    fill = mode == "fill"
    token, prefs = _read_key(), _read_ui_settings()
    if resolved:
        model_id, version_id, how = resolved
    else:
        if progress:
            progress("looking up the exact version")
        model_id, version_id, how = _resolve_version(module, name, lora_dir, token, progress)
    if not str(model_id).isdigit():
        return False, "No Civitai model found for this LoRA (no model ID and its hash is unknown to Civitai)", 0
    if not version_id:
        return False, ("Civitai does not recognise this file (hash not found), so its exact version is unknown. "
                       "Nothing was changed."), 0

    local = _local_sidecar_media(lora_dir, name)
    flags = _local_flags(local)
    allowed = {k for k in ("image", "video") if prefs["download_" + k + "s"]}
    need_gal = bool(prefs["download_gallery"]) and not flags["gallery"]
    if fill:
        need = {"image": bool(prefs["download_images"]) and not flags["image"],
                "video": bool(prefs["download_videos"]) and not flags["video"]}
        if not (need["image"] or need["video"] or need_gal):
            return True, "nothing missing", 0
        if need_gal:
            limit, per_kind, kinds = prefs["gallery_limit"], prefs["gallery_limit"], allowed
        else:
            limit, per_kind, kinds = 2, 1, {k for k, n in need.items() if n}
    elif prefs["download_gallery"]:
        limit, per_kind, kinds = prefs["gallery_limit"], prefs["gallery_limit"], allowed
    else:
        limit, per_kind, kinds = 2, 1, allowed

    items = _refresh_media_items(str(model_id), str(version_id), token, limit, per_kind, kinds)
    neg_key = "v" + str(version_id) if version_id else str(model_id)
    if fill:
        have = {i["kind"] for i in items}
        for kind in ("image", "video"):
            if need[kind] and kind not in have:
                _neg_mark(neg_key, kind)
        if need_gal and len(items) + len(local) < 2:
            _neg_mark(neg_key, "gallery")
    if not items:
        return False, f"Civitai has no usable media for this {'version' if version_id else 'model'}", 0

    stem = os.path.splitext(os.path.basename(name))[0]
    stage = _cache_root() / f"_refresh_{hashlib.sha1((lora_dir + name).encode()).hexdigest()[:10]}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    fresh, failed, dupes, backup = [], 0, 0, None
    sources: dict = {}
    try:
        for i, item in enumerate(items):
            if progress:
                progress(f"downloading {i + 1}/{len(items)}")
            base = stage / f"{i:03d}"
            try:
                ok = _safe_download(item["url"], base, item["kind"] == "video", token)
            except Exception:
                ok = False
            got = next((f for f in sorted(stage.glob(f"{i:03d}.*")) if f.suffix != ".part"), None) if ok else None
            if got:
                fresh.append(got)
                sources[got] = item["url"]
            else:
                failed += 1
            time.sleep(0.15)
        if fill:
            known = set()
            for _k, path in local:
                try:
                    known.add(_sha1_file(path))
                except OSError:
                    pass
            kept = []
            for f in fresh:
                digest = _sha1_file(f)
                if digest in known:
                    dupes += 1
                    continue
                known.add(digest)
                kept.append(f)
            fresh = kept
            if need_gal:
                fresh = fresh[:max(0, prefs["gallery_limit"] - len(local))]
                if not failed and len(local) + len(fresh) < 2:
                    _neg_mark(neg_key, "gallery")
        if not fresh:
            if fill:
                return True, ("nothing new (already present)" if dupes else "all downloads failed") + \
                    (f"; {failed} failed" if failed else ""), 0
            return False, "All downloads failed (rate limit or network); nothing was changed", 0

        write_dir = local[0][1].parent if local else Path(os.path.dirname(os.path.join(lora_dir, name)))
        pattern = re.compile(r"^" + re.escape(stem) + r"\.preview(?:\.(\d+))?\.[A-Za-z0-9]+$", re.IGNORECASE)
        old_files = [f for f in os.listdir(write_dir) if pattern.match(f)]
        if fill:
            used = {int(pattern.match(f).group(1) or 0) for f in old_files}
            first = (max(used) + 1) if used else 0
        else:
            first = 0
            if old_files:
                backup = _STATE_DIR / "preview_backups" / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
                backup.mkdir(parents=True, exist_ok=True)
                for f in old_files:
                    shutil.move(str(write_dir / f), str(backup / f))
        for offset, src in enumerate(fresh):
            index = first + offset
            dest = write_dir / (f"{stem}.preview{src.suffix}" if index == 0 else f"{stem}.preview.{index}{src.suffix}")
            shutil.move(str(src), str(dest))
            _remember_source(dest, sources[src], version_id)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    _DIR_CACHE.clear()
    if not fill:
        _store_default_preview(lora_dir, name, "")
    source = f"version {version_id}" if version_id else f"model {model_id}"
    text = f"{'Added' if fill else 'Replaced previews:'} {len(fresh)} file(s) from {source}"
    if how.startswith("model only"):
        text += " (exact version unknown - used the model's gallery)"
    if backup:
        text += f"; old files moved to {backup}"
    if dupes:
        text += f"; {dupes} duplicate(s) skipped"
    if failed:
        text += f"; {failed} failed"
    return True, text, len(fresh)


# --------------------------------------------------------------------------
# generation info (prompt, steps, ...) of one preview: inside the file first, then Civitai
# --------------------------------------------------------------------------
_PREVIEW_SOURCES_PATH = _STATE_DIR / "civitai_preview_sources.json"   # sha1 of file -> where it came from


def _remember_source(path: Path, url: str, version_id: str) -> None:
    try:
        with _FILE_LOCK:
            data = dict(_load_json(_PREVIEW_SOURCES_PATH, {}) or {})
            data[_sha1_file(path)] = {"url": url, "versionId": str(version_id or "")}
            _save_json(_PREVIEW_SOURCES_PATH, data)
    except Exception:
        pass


def _mp4_comments(path: Path) -> list[str]:
    """Text of the comment / prompt tags in the MP4 'moov' box (read without loading the video data)."""
    def boxes(buf):
        pos = 0
        while pos + 8 <= len(buf):
            size, kind, head = int.from_bytes(buf[pos:pos + 4], "big"), buf[pos + 4:pos + 8], 8
            if size == 1:
                size, head = int.from_bytes(buf[pos + 8:pos + 16], "big"), 16
            elif size == 0:
                size = len(buf) - pos
            if size < head:
                return
            yield kind, buf[pos + head:pos + size]
            pos += size

    moov = b""
    with open(path, "rb") as handle:
        while True:
            header = handle.read(8)
            if len(header) < 8:
                break
            size, kind, head = int.from_bytes(header[:4], "big"), header[4:], 8
            if size == 1:
                size, head = int.from_bytes(handle.read(8), "big"), 16
            if size < head:
                break
            if kind == b"moov":
                moov = handle.read(min(size - head, 16 * 1024 * 1024))
                break
            handle.seek(size - head, 1)

    found, keys = [], []

    def walk(buf):
        for kind, body in boxes(buf):
            if kind == b"udta":
                walk(body)
            elif kind == b"meta":
                walk(body[4:] if body[:4] == b"\0\0\0\0" else body)
            elif kind == b"keys":
                keys[:] = [k.decode("utf-8", "ignore") for _t, k in boxes(body[8:])]
            elif kind == b"ilst":
                for tag, item in boxes(body):
                    number = int.from_bytes(tag, "big")
                    label = keys[number - 1] if 0 < number <= len(keys) else ""
                    if tag in (b"\xa9cmt", b"desc") or label.lower() in ("comment", "prompt", "parameters"):
                        for sub, data in boxes(item):
                            if sub == b"data":
                                found.append(data[8:].decode("utf-8", "ignore"))

    walk(moov)
    return found


def _embedded_texts(path: Path) -> list[str]:
    if path.suffix.lower() in (".mp4", ".mov"):
        return _mp4_comments(path)
    from PIL import Image
    texts = []
    with Image.open(path) as image:
        for key in ("parameters", "prompt", "comment", "Comment", "Description"):
            value = image.info.get(key)
            if isinstance(value, bytes):
                value = value.decode("utf-8", "ignore")
            if isinstance(value, str):
                texts.append(value)
        exif = image.getexif()
        for value in (exif.get_ifd(0x8769).get(0x9286), exif.get(0x010E)):
            if isinstance(value, bytes):
                prefix, body = value[:8], value[8:]
                if prefix.startswith(b"UNICODE"):
                    value = body.decode("utf-16-be" if body[:1] == b"\0" else "utf-16-le", "ignore")
                else:
                    value = (body if prefix.startswith(b"ASCII") else value).decode("utf-8", "ignore")
            if isinstance(value, str):
                texts.append(value)
    return [t.strip("\0 \r\n") for t in texts if t.strip("\0 \r\n")]


_INFO_LABELS = {"model": "Model", "modeltype": "Model", "basemodel": "Base model", "steps": "Steps",
                "numinferencesteps": "Steps", "sampler": "Sampler", "samplername": "Sampler",
                "samplesolver": "Sampler", "scheduler": "Scheduler", "cfgscale": "CFG", "cfg": "CFG",
                "guidancescale": "CFG", "seed": "Seed", "noiseseed": "Seed", "size": "Size",
                "resolution": "Size", "shift": "Shift", "flowshift": "Shift", "unetname": "Model",
                "ckptname": "Model", "models": "Model", "resources": "Resources", "loraname": "LoRA", "loras": "LoRA", "activatedloras": "LoRA"}


def _new_info() -> dict:
    return {"prompt": "", "negative": "", "fields": {}}


def _add_field(info: dict, key: str, value) -> None:
    label = _INFO_LABELS.get(re.sub(r"[^a-z]", "", str(key).lower()))
    if not label or value in (None, "", [], {}):
        return
    if isinstance(value, list):
        value = ", ".join(str(v.get("name") or v) if isinstance(v, dict) else str(v) for v in value)
    values = info["fields"].setdefault(label, [])
    if str(value) not in values:
        values.append(str(value))


def _info_from_dict(data: dict) -> dict:
    """Flat metadata (Civitai 'meta', Wan2GP settings) -> {prompt, negative, fields}."""
    info = _new_info()
    for key, value in data.items():
        plain = re.sub(r"[^a-z]", "", str(key).lower())
        if plain in ("prompt", "positiveprompt") and isinstance(value, str):
            info["prompt"] = value
        elif plain == "negativeprompt" and isinstance(value, str):
            info["negative"] = value
        else:
            _add_field(info, key, value)
    return info


def _info_from_graph(graph: dict) -> dict:
    """ComfyUI API graph: follow the sampler's positive / negative links to their text."""
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict) and isinstance(v.get("inputs"), dict)}
    info = _new_info()

    def text_of(link, depth=0):
        if isinstance(link, str):
            return link
        if not isinstance(link, list) or not link or depth > 8:
            return ""
        inputs = nodes.get(str(link[0]), {}).get("inputs", {})
        for key in ("text", "positive_prompt", "prompt", "string", "value", "positive",
                    "conditioning", "text_embeds"):
            if key in inputs:
                found = text_of(inputs[key], depth + 1)
                if found:
                    return found
        return ""

    for node in nodes.values():
        inputs = node["inputs"]
        for key, value in inputs.items():
            if not isinstance(value, (list, dict)):
                _add_field(info, key, value)
        if "positive_prompt" in inputs:
            info["prompt"] = info["prompt"] or text_of(inputs["positive_prompt"])
            info["negative"] = info["negative"] or text_of(inputs.get("negative_prompt"))
        if "positive" in inputs and "negative" in inputs:
            info["prompt"] = info["prompt"] or text_of(inputs["positive"])
            info["negative"] = info["negative"] or text_of(inputs["negative"])
    if not info["prompt"]:
        texts = [n["inputs"].get("text") for n in nodes.values()]
        info["prompt"] = "\n\n".join(t for t in texts if isinstance(t, str) and t.strip())
    return info


def _parse_info_text(text: str) -> dict:
    text = text.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return _new_info()
        graph = data.get("prompt")
        if isinstance(graph, str) and graph.lstrip().startswith("{"):
            try:
                graph = json.loads(graph)
            except ValueError:
                pass
        if isinstance(graph, dict):
            return _info_from_graph(graph)
        if any(isinstance(v, dict) and "class_type" in v for v in data.values()):
            return _info_from_graph(data)
        return _info_from_dict(data)
    match = re.search(r"(?m)^Steps: \d+.*$", text)      # "parameters" text of A1111 / Forge
    if not match:
        return _new_info()
    head, _sep, negative = text[:match.start()].partition("Negative prompt:")
    info = _info_from_dict(dict(re.findall(r'([A-Za-z ]+): ("[^"]*"|[^,]*)', match.group(0))))
    info.update(prompt=head.strip(), negative=negative.strip())
    return info


_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_META_CACHE: dict = {}


def _civitai_meta(url: str, version_id: str, token: str) -> dict:
    """'meta' of the Civitai image with this URL (empty if the uploader published none)."""
    wanted = _UUID_RE.search(url)
    if not wanted or not str(version_id).isdigit():
        return {}
    hit = _META_CACHE.get(version_id)
    if not hit or time.time() - hit[0] > 600:
        found, cursor = {}, ""
        for _page in range(5):
            params = {"modelVersionId": version_id, "withMeta": "true", "nsfw": "X", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            parsed = _request_json(f"{API_ROOT}/images?{urllib.parse.urlencode(params)}", token=token)
            for item in parsed.get("items", []):
                key = _UUID_RE.search(str(item.get("url") or ""))
                if key:
                    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                    meta = dict(meta["meta"] if isinstance(meta.get("meta"), dict) else meta)
                    if item.get("baseModel"):
                        meta.setdefault("baseModel", item["baseModel"])
                    if isinstance(item.get("modelVersionIds"), list):
                        meta["_versionIds"] = item["modelVersionIds"]
                    found[key.group(0).lower()] = meta
            cursor = str((parsed.get("metadata") or {}).get("nextCursor") or "")
            if not cursor or wanted.group(0).lower() in found:
                break
        hit = (time.time(), found)
        _META_CACHE[version_id] = hit
    return hit[1].get(wanted.group(0).lower(), {})


def _preview_info(path: Path) -> dict:
    """{"ok", "prompt", "negative", "fields": [[label, value]], "source"} or {"ok": False, "msg"}."""
    def done(info, source):
        if not (info["prompt"] or info["negative"] or info["fields"]):
            return None
        return {"ok": True, "prompt": info["prompt"], "negative": info["negative"], "source": source,
                "fields": [[k, ", ".join(v)] for k, v in info["fields"].items()]}

    try:
        for text in _embedded_texts(path):
            result = done(_parse_info_text(text), "stored in the file")
            if result:
                return result
    except Exception:
        pass
    record = _preview_record(path)
    if "meta" not in record:
        if record and not record.get("url"):
            return {"ok": False, "msg": "This preview is not one of Civitai's media for this LoRA version, "
                    "so there is no generation info for it."}
        return {"ok": False, "msg": "No generation info saved yet. Run \u201cDownload Missing\u201d to prepare it."}
    return done(_info_from_dict(record["meta"]), "Civitai") or {
        "ok": False, "msg": "Civitai has no generation info for this preview."}


# --------------------------------------------------------------------------
# resources used for a preview (checkpoint / LoRAs): names, links, "do I have it", LoRA download
# --------------------------------------------------------------------------
_LORA_TYPES = {"lora", "locon", "lycoris", "dora"}
_VERSION_INFO: dict = {}


def _version_info(key: str, token: str, by_hash: bool = False) -> dict:
    """/model-versions/{id} (or by-hash/{hash}); {} when Civitai does not know it. Cached."""
    cached = _VERSION_INFO.get(key)
    if cached is not None:
        return cached
    route = "by-hash/" if by_hash else ""
    try:
        info = _request_json(f"{API_ROOT}/model-versions/{route}{urllib.parse.quote(key, safe='')}",
                             token=token, timeout=25, max_bytes=8 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        info = {}
    info = info if isinstance(info, dict) else {}
    _VERSION_INFO[key] = info
    return info


def _primary_file(info: dict) -> dict:
    files = [f for f in info.get("files") or [] if isinstance(f, dict)]
    models = [f for f in files if f.get("type") in (None, "Model", "Pruned Model")] or files
    return next((f for f in models if f.get("primary")), models[0] if models else {})


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(str(name).replace("\\", "/")))[0].lower()


def _local_index(module, lora_dir: str) -> dict:
    """What is already in the active LoRA folder (no hashing): file names, cached hashes, version ids."""
    hashes = _load_json(_HASH_LOOKUP_PATH, {}) or {}
    index = {"stems": set(), "sha": set(), "versions": set()}
    for name in module._scan_dir(lora_dir):
        index["stems"].add(_stem(name))
        entry = hashes.get(str((Path(lora_dir) / name).resolve())) or {}
        sha = str(entry.get("sha256") or "").lower()
        if sha:
            index["sha"].update((sha, sha[:10]))
        for version in (entry.get("versionId"), _info_data(lora_dir, name).get("id")):
            if str(version or "").isdigit():
                index["versions"].add(str(version))
    return index


def _have(index: dict, version_id: str, file: dict, name: str) -> bool:
    hashes = {str(v).lower() for k, v in (file.get("hashes") or {}).items() if k in ("SHA256", "AutoV2")}
    return (version_id in index["versions"] or bool(hashes & index["sha"])
            or _stem(file.get("name") or name) in index["stems"])


def _meta_refs(meta: dict) -> list[dict]:
    refs = []
    for entry in (meta.get("civitaiResources") or []) + (meta.get("resources") or []):
        if isinstance(entry, dict):
            refs.append({"version": str(entry.get("modelVersionId") or ""), "hash": str(entry.get("hash") or ""),
                         "name": str(entry.get("name") or entry.get("modelName") or ""),
                         "type": str(entry.get("type") or "").lower(), "weight": entry.get("weight")})
    for version in meta.get("_versionIds") or []:
        refs.append({"version": str(version), "hash": "", "name": "", "type": "", "weight": None})
    return refs[:40]


def _resource_list(meta: dict, token: str) -> list[dict]:
    """Names and links of the resources in `meta` (network). Errors propagate, so a partial list is never saved."""
    out, by_version, unresolved = [], {}, []
    for ref in _meta_refs(meta):
        info = {}
        if ref["version"].isdigit():
            info = _version_info(ref["version"], token)
        elif ref["hash"]:
            info = _version_info(ref["hash"], token, by_hash=True)
        version = str(info.get("id") or "")
        if not version:
            if ref["name"]:
                unresolved.append(ref)
            continue
        if version in by_version:
            if by_version[version]["weight"] is None:
                by_version[version]["weight"] = ref["weight"]
            continue
        model, file = info.get("model") or {}, _primary_file(info)
        kind = str(model.get("type") or ref["type"]).lower()
        item = {"type": kind, "name": f"{model.get('name') or ref['name']} - {info.get('name') or ''}".strip(" -"),
                "weight": ref["weight"], "versionId": version, "base": str(info.get("baseModel") or ""),
                "url": f"https://civitai.com/models/{info.get('modelId')}?modelVersionId={version}",
                "file": str(file.get("name") or ""), "sizeMB": round(float(file.get("sizeKB") or 0) / 1024),
                "hashes": {k: v for k, v in (file.get("hashes") or {}).items() if k in ("SHA256", "AutoV2")},
                "alias": ref["name"], "lora": kind in _LORA_TYPES}
        by_version[version] = item
        out.append(item)
    known = {_stem(i["file"]) for i in out} | {i["name"].lower() for i in out}
    for ref in unresolved:                                   # only a name was published
        if _stem(ref["name"]) in known or ref["name"].lower() in known:
            continue
        known.add(ref["name"].lower())
        out.append({"type": ref["type"], "name": ref["name"], "weight": ref["weight"], "versionId": "",
                    "url": "", "file": "", "alias": ref["name"], "lora": ref["type"] in _LORA_TYPES})
    return out


def _preview_record(path: Path) -> dict:
    return (_load_json(_PREVIEW_SOURCES_PATH, {}) or {}).get(_sha1_file(path)) or {}


def _save_record(sha1: str, record: dict) -> None:
    with _FILE_LOCK:
        data = dict(_load_json(_PREVIEW_SOURCES_PATH, {}) or {})
        data[sha1] = record
        _save_json(_PREVIEW_SOURCES_PATH, data)


def _preview_resources(module, path: Path, lora_dir: str) -> list[dict]:
    """Saved resource list + what is in the LoRA folder now. No network."""
    resources = _preview_record(path).get("resources") or []
    if not resources:
        return []
    index = _local_index(module, lora_dir)
    return [dict(r, have=bool(r["lora"]) and _have(index, r["versionId"], {"name": r["file"], "hashes": r.get("hashes")},
                                                  r.get("alias") or r["name"])) for r in resources]


def _pending_info(lora_dir: str, name: str) -> tuple[list, list]:
    """(files whose Civitai source is unknown, files with a source but no saved info yet)."""
    data = _load_json(_PREVIEW_SOURCES_PATH, {}) or {}
    unknown, unprepared = [], []
    for _kind, path in _local_sidecar_media(lora_dir, name):
        try:
            sha1 = _sha1_file(path)
        except OSError:
            continue
        record = data.get(sha1)
        if not record:
            unknown.append(sha1)
        elif record.get("url") and record.get("prepared") != 2:
            unprepared.append(sha1)
    return unknown, unprepared


def _prepare_info(lora_dir: str, name: str, version_id: str, progress=None) -> tuple[int, int]:
    """Save prompt / settings / resources for the previews of one LoRA, so the enlarge view only reads them.

    Previews with an unknown source (downloaded earlier or by another tool) are recognised by downloading
    the version's media to a temporary folder and comparing bytes. The user's files are never changed.
    Returns (previews prepared, previews that are not among this version's media).
    """
    import shutil
    token = _read_key()
    unknown, _unprepared = _pending_info(lora_dir, name)
    wanted = set(unknown)
    if wanted and str(version_id).isdigit():
        stage = _cache_root() / f"_match_{hashlib.sha1((lora_dir + name).encode()).hexdigest()[:10]}"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        failed = 0
        try:
            items = [i for i in _version_media_cached(str(version_id), token) if _media_kind(i)]
            for number, item in enumerate(items):
                if not wanted:
                    break
                if progress:
                    progress(f"matching existing previews {number + 1}/{len(items)}")
                url = str(item.get("url") or "")
                try:
                    ok = _safe_download(url, stage / f"{number:03d}", _media_kind(item) == "video", token)
                except Exception:
                    ok = False
                got = next((f for f in stage.glob(f"{number:03d}.*") if f.suffix != ".part"), None) if ok else None
                if not got:
                    failed += 1
                    continue
                sha1 = _sha1_file(got)
                if sha1 in wanted:
                    _save_record(sha1, {"url": url, "versionId": str(version_id)})
                    wanted.discard(sha1)
                got.unlink()
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        if not failed:                     # remember, so they are not compared again on every run
            for sha1 in wanted:
                _save_record(sha1, {"url": "", "versionId": str(version_id)})
    prepared = 0
    _known, unprepared = _pending_info(lora_dir, name)
    for number, sha1 in enumerate(unprepared):
        if progress:
            progress(f"saving generation info {number + 1}/{len(unprepared)}")
        record = (_load_json(_PREVIEW_SOURCES_PATH, {}) or {})[sha1]
        meta = _civitai_meta(record["url"], record.get("versionId", ""), token)
        # The image comes from this LoRA version's own gallery, so that LoRA belongs in the list even
        # when the public API omits it from the image's meta.
        own = list(meta.get("_versionIds") or []) + [record.get("versionId")]
        resources = _resource_list(dict(meta, _versionIds=[v for v in own if v]), token)
        _save_record(sha1, dict(record, meta=meta, resources=resources, prepared=2))
        prepared += 1
    return prepared, len(wanted)


class _CrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Civitai redirects downloads to a storage host: the API key must not travel there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


def _open_download(url: str, token: str):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ("civitai.com", "civitai.red"):
        raise ValueError("Unexpected download address")
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = "Bearer " + token
    opener = urllib.request.build_opener(_CrossHostRedirect)
    return opener.open(urllib.request.Request(url, headers=headers), timeout=60)


def _download_lora(module, version_id: str, lora_dir: str, progress=None) -> tuple[str, str]:
    """Download one LoRA version into the active folder. Returns (file name, message)."""
    token = _read_key()
    info = _version_info(version_id, token)
    file = _primary_file(info)
    name = os.path.basename(str(file.get("name") or "").replace("\\", "/"))
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name)
    if str((info.get("model") or {}).get("type") or "").lower() not in _LORA_TYPES:
        raise ValueError("Only LoRA files can be downloaded here")
    if not name.lower().endswith(".safetensors"):
        raise ValueError("Only .safetensors files are downloaded")
    expected = str((file.get("hashes") or {}).get("SHA256") or "").lower()
    target = Path(lora_dir) / name
    if target.exists():
        raise ValueError(f"A file named {name} already exists; nothing was overwritten")
    part = target.with_name(name + ".part")
    digest, done, last = hashlib.sha256(), 0, -1
    try:
        with _open_download(str(file.get("downloadUrl") or ""), token) as response:
            if response.headers.get_content_type() == "text/html":
                raise ValueError("Civitai asked for a login (check the API key, or the file needs Early Access)")
            total = int(response.headers.get("Content-Length") or 0)
            with open(part, "wb") as handle:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    step = int(done * 100 / total) if total else done // (25 * 1024 * 1024)
                    if progress and step != last:
                        last = step
                        progress(f"downloading {name}: " + (f"{step}% of " if total else "")
                                 + f"{(total or done) / 1048576:.0f} MB")
        sha256 = digest.hexdigest()
        if (total and done != total) or (expected and sha256 != expected):
            raise ValueError("Downloaded file is incomplete or does not match Civitai's hash; it was removed")
        os.replace(part, target)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ValueError("Civitai refused the download (check the API key, or the file needs Early Access)")
        raise
    finally:
        if part.exists():
            part.unlink()
    _DIR_CACHE.clear()
    model_id = str(info.get("modelId") or "")
    _hash_cache_store(target, sha256=sha256, modelId=model_id, versionId=version_id,
                      status="downloaded from Civitai", checked=time.time())
    message = f"Downloaded {name}"
    try:                                  # previews are a bonus; the LoRA itself is already in place
        _refresh_one_lora(module, name, lora_dir, progress, mode="fill",
                          resolved=(model_id, version_id, "download"))
        _prepare_info(lora_dir, name, version_id, progress)
    except Exception as exc:
        message += " (previews failed: " + _short_error(exc) + ")"
    return name, message


def _parse_civitai_link(link: str, token: str) -> tuple[str, str]:
    """(model_id, version_id) from a Civitai model page address."""
    parsed = urllib.parse.urlparse(str(link).strip())
    host = (parsed.hostname or "").lower().removeprefix("www.")
    match = re.match(r"^/models/(\d+)", parsed.path)
    if parsed.scheme not in ("http", "https") or host not in ("civitai.com", "civitai.red") or not match:
        raise ValueError("Paste a model page link such as https://civitai.com/models/123?modelVersionId=456")
    model_id = match.group(1)
    version = (urllib.parse.parse_qs(parsed.query).get("modelVersionId") or [""])[0]
    if version:
        info = _version_info(version, token) if version.isdigit() else {}
        if str(info.get("modelId") or "") != model_id:
            raise ValueError("That version was not found on this model")
        return model_id, version
    model = _request_json(f"{API_ROOT}/models/{model_id}", token=token)
    versions = [str(v.get("id")) for v in model.get("modelVersions") or [] if isinstance(v, dict)]
    if len(versions) != 1:
        raise ValueError("This model has several versions: open the one you want and copy that link "
                         "(it contains modelVersionId)")
    return model_id, versions[0]


def _set_civitai_link(module, name: str, lora_dir: str, link: str, progress=None) -> tuple[bool, str]:
    """Remember the user's link and replace the previews with that version's media."""
    token = _read_key()
    model_id, version_id = _parse_civitai_link(link, token)
    before = _override(lora_dir, name)
    _set_override(lora_dir, name, {"model": model_id, "version": version_id})
    ok = False
    try:
        ok, text, _n = _refresh_one_lora(module, name, lora_dir, progress)
    finally:
        if not ok:
            _set_override(lora_dir, name, before)
    if ok:
        try:
            _prepare_info(lora_dir, name, version_id, progress)
        except Exception as exc:
            text += "; generation info not saved: " + _short_error(exc)
    return ok, text


def _remove_previews(name: str, lora_dir: str) -> str:
    """Move this LoRA's preview files to the backup folder and stop using its (wrong) model ID."""
    import shutil
    files = [path for _kind, path in _local_sidecar_media(lora_dir, name)]
    stem = os.path.splitext(os.path.basename(name))[0]
    backup = _STATE_DIR / "preview_backups" / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    if files:
        backup.mkdir(parents=True, exist_ok=True)
    moved = 0
    while files:                      # extra folders may hold another set behind the first one
        for path in files:
            target = backup / path.name
            if target.exists():
                target = backup / f"{moved}_{path.name}"
            shutil.move(str(path), str(target))
            moved += 1
        _DIR_CACHE.clear()
        files = [path for _kind, path in _local_sidecar_media(lora_dir, name)]
    _set_override(lora_dir, name, {"ignore": True})
    _store_default_preview(lora_dir, name, "")
    return f"Removed {moved} preview file(s)" + (f"; moved to {backup}" if moved else "")


def _open_folder(path: str) -> None:
    """Show the LoRA file in the file manager of the computer that runs Wan2GP."""
    import subprocess
    import sys
    path = os.path.normpath(path)
    if os.name == "nt":
        subprocess.Popen(f'explorer /select,"{path}"')      # a string: explorer needs this exact quoting
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])


def _do_command(self, cmd, state_value=None, progress=None) -> str:
    """set_default / reset_default for one LoRA. Always answers with one JSON string."""
    try:
        request = json.loads(cmd or "{}")
    except Exception:
        return json.dumps({"id": "", "ok": False, "msg": "bad command"})
    reply = {"id": request.get("id"), "op": request.get("op"), "name": request.get("name"), "ok": False}
    try:
        if request.get("op") == "list":
            _DIR_CACHE.clear()
            meta_cache, found = {}, {}
            for name in [str(n) for n in (request.get("names") or [])]:
                lora_dir, full = _validated_lora(self, state_value, name)
                if lora_dir:
                    found[name] = {"items": _civ_media_for(_PLUGIN_MODULE, name, lora_dir, meta_cache),
                                   "has_default": bool(_get_default_preview(lora_dir, name)),
                                   "civ_url": _civitai_link(_PLUGIN_MODULE, name, lora_dir, meta_cache)}
            reply.update(loras=found, ok=True)
            return json.dumps(reply)
        name = str(request.get("name") or "")
        lora_dir, full = _validated_lora(self, state_value, name)
        if not lora_dir:
            reply["msg"] = "LoRA file or folder not found"
            return json.dumps(reply)
        module = _PLUGIN_MODULE
        if request.get("op") == "open_folder":
            _open_folder(full)
            reply["ok"] = True
            return json.dumps(reply)
        if request.get("op") == "info":
            wanted = str(request.get("p") or "")
            if wanted not in {m.get("p") for m in _civ_media_for(module, name, lora_dir, {})}:
                reply["msg"] = "That preview does not belong to this LoRA"
                return json.dumps(reply)
            reply.update(_preview_info(Path(wanted)))
            try:
                resources = _preview_resources(module, Path(wanted), lora_dir)
            except Exception as exc:
                resources = []
                reply["res_error"] = _short_error(exc)
            if resources:
                if not reply["ok"]:
                    reply.update(ok=True, prompt="", negative="", fields=[], source="Civitai", msg="")
                reply["resources"] = resources
            return json.dumps(reply)
        if request.get("op") == "get_resource":
            wanted, version = str(request.get("p") or ""), str(request.get("versionId") or "")
            if wanted not in {m.get("p") for m in _civ_media_for(module, name, lora_dir, {})}:
                reply["msg"] = "That preview does not belong to this LoRA"
                return json.dumps(reply)
            allowed = {r["versionId"] for r in _preview_resources(module, Path(wanted), lora_dir)
                       if r["lora"] and r["versionId"]}
            if version not in allowed:
                reply["msg"] = "That LoRA is not listed for this preview"
                return json.dumps(reply)
            reply["file"], reply["msg"] = _download_lora(module, version, lora_dir, progress)
            reply["ok"] = True
            return json.dumps(reply)
        if request.get("op") == "set_default":
            wanted = str(request.get("p") or "")
            known = {m.get("p") for m in _civ_media_for(module, name, lora_dir, {})}
            if wanted not in known:
                reply["msg"] = "That preview does not belong to this LoRA"
                return json.dumps(reply)
            _store_default_preview(lora_dir, name, wanted)
        elif request.get("op") == "reset_default":
            _store_default_preview(lora_dir, name, "")
        elif request.get("op") == "set_link":
            ok, reply["msg"] = _set_civitai_link(module, name, lora_dir, request.get("link") or "", progress)
            if not ok:
                return json.dumps(reply)
        elif request.get("op") == "remove_previews":
            reply["msg"] = _remove_previews(name, lora_dir)
            placeholder = getattr(module, "_default_thumbnail_url", None)
            reply["placeholder"] = placeholder() if callable(placeholder) else ""
        elif request.get("op") == "clear_link":
            _set_override(lora_dir, name, {})
            reply["msg"] = "Manual choice cleared"
        elif request.get("op") == "refresh":
            ok, text, _n = _refresh_one_lora(module, name, lora_dir, progress)
            if ok:
                try:
                    _prepare_info(lora_dir, name, _cached_version_id(lora_dir, name), progress)
                except Exception as exc:
                    text += "; generation info not saved: " + _short_error(exc)
            reply["msg"] = text
            if not ok:
                return json.dumps(reply)
        else:
            reply["msg"] = "unknown command"
            return json.dumps(reply)
        reply["items"] = _civ_media_for(module, name, lora_dir, {})
        reply["civ_url"] = _civitai_link(module, name, lora_dir, {})
        reply["manual"] = bool(_override(lora_dir, name))
        reply["has_default"] = bool(_get_default_preview(lora_dir, name))
        reply["ok"] = True
    except Exception as exc:
        reply["msg"] = _short_error(exc)
    return json.dumps(reply)


def _command_stream(self, cmd, state_value=None):
    """Yields (reply JSON or None, status box text or None). Only the re-download reports its stages."""
    try:
        request = json.loads(cmd or "{}")
        op, name = request.get("op"), str(request.get("name") or "")
    except Exception:
        op, name = "", ""
    if op not in ("refresh", "get_resource", "set_link"):
        yield _do_command(self, cmd, state_value), None
        return
    action = {"refresh": "Re-download", "get_resource": "LoRA download", "set_link": "Set link"}[op]
    head = f"[1/1] {name}\nStage: "
    yield None, head + "starting " + action.lower()
    reply = yield from _run_threaded(
        lambda report: _do_command(self, cmd, state_value, report),
        wrap=lambda m: (None, head + m),
    )
    result = json.loads(reply)
    title = action + (" finished" if result.get("ok") else " failed")
    yield reply, f"{title} \u00b7 LoRA: {name} \u00b7 Result: {result.get('msg') or ''}"


def _do_upload(self, files, target, state_value=None) -> str:
    """Copy picked image/video files next to the LoRA as <stem>.preview[.N].<ext>."""
    nonce, _sep, name = str(target or "").partition("|")
    reply = {"id": nonce, "op": "add", "name": name, "ok": False, "added": 0}
    try:
        lora_dir, _full = _validated_lora(self, state_value, name)
        if not lora_dir:
            reply["msg"] = "LoRA file or folder not found"
            return json.dumps(reply)
        if not files:
            reply["msg"] = "No file received"
            return json.dumps(reply)
        if not isinstance(files, (list, tuple)):
            files = [files]
        local = _local_sidecar_media(lora_dir, name)
        write_dir = local[0][1].parent if local else Path(os.path.dirname(os.path.join(lora_dir, name)))
        stem = os.path.splitext(os.path.basename(name))[0]
        pattern = re.compile(r"^" + re.escape(stem) + r"\.preview(?:\.(\d+))?\.[A-Za-z0-9]+$", re.IGNORECASE)
        used = set()
        for filename in os.listdir(write_dir):
            match = pattern.match(filename)
            if match:
                used.add(int(match.group(1)) if match.group(1) else 0)
        index = (max(used) + 1) if used else 0
        added, skipped = 0, 0
        for entry in files:
            source = str(getattr(entry, "path", None) or getattr(entry, "name", None) or entry)
            ext = os.path.splitext(source)[1].lower()
            kind = _UPLOAD_KINDS.get(ext)
            try:
                size = os.path.getsize(source)
            except OSError:
                size = -1
            if not kind or size < 0 or size > (MAX_VIDEO_BYTES if kind == "v" else MAX_IMAGE_BYTES):
                skipped += 1
                continue
            destination = write_dir / (f"{stem}.preview{ext}" if index == 0 else f"{stem}.preview.{index}{ext}")
            import shutil
            shutil.copy2(source, destination)
            index += 1
            added += 1
        _DIR_CACHE.clear()
        reply["added"] = added
        reply["items"] = _civ_media_for(_PLUGIN_MODULE, name, lora_dir, {})
        reply["has_default"] = bool(_get_default_preview(lora_dir, name))
        reply["ok"] = added > 0
        if not added:
            reply["msg"] = "No supported file (images or mp4/webm up to the size limit)"
        elif skipped:
            reply["msg"] = f"{skipped} file(s) skipped"
    except Exception as exc:
        reply["msg"] = _short_error(exc)
    return json.dumps(reply)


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
                    _start_model_download(model_id, _local_flags(local),
                                          _cached_version_id(lora_dir, real_name, model_id))   # never hashes in the UI callback
                if local:                                                # files next to the LoRA win
                    kind, path = next(((k, p) for k, p in local if k == "i"), local[0])
                    url = plugin_module._gradio_file_url(str(path))
                    if url:
                        return url
            except Exception:
                pass
            if _override(lora_dir, real_name):
                return ""            # the plugin's cache is keyed by the old, wrong model ID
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
                data = args[0] if args else kwargs.get("data")
                return _add_thumb_arrows(plugin_module, result, lora_dir, data)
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

                # hidden channel used by the right-click menu / lightbox (see _THUMB_JS)
                gr.HTML("<style>.civ-hidden{position:absolute!important;left:-99999px!important;width:1px!important;"
                        "height:1px!important;overflow:hidden!important;opacity:0!important;pointer-events:none!important}</style>")
                refs["cmd_box"] = gr.Textbox(value="", show_label=False, container=False,
                                             elem_id="civ_cmd", elem_classes=["civ-hidden"])
                refs["cmd_out"] = gr.Textbox(value="", show_label=False, container=False,
                                             elem_id="civ_cmd_out", elem_classes=["civ-hidden"])
                refs["cmd_target"] = gr.Textbox(value="", show_label=False, container=False,
                                                elem_id="civ_target", elem_classes=["civ-hidden"])
                refs["cmd_go"] = original_button("go", elem_id="civ_cmd_go", elem_classes=["civ-hidden"])
                refs["upload"] = gr.UploadButton("Add preview", file_count="multiple", file_types=["image", "video"],
                                                 elem_id="civ_upload", elem_classes=["civ-hidden"])

                def command_callback(cmd, state_value=None):
                    for reply, status in _command_stream(self, cmd, state_value):
                        yield (gr.update() if reply is None else reply,
                               gr.update() if status is None else status)

                def upload_callback(files, target, state_value=None):
                    return _do_upload(self, files, target, state_value)

                refs["cmd_go"].click(fn=command_callback, inputs=[refs["cmd_box"]] + inputs,
                                     outputs=[refs["cmd_out"], refs["download_status"]],
                                     show_progress="hidden")
                refs["upload"].upload(fn=upload_callback, inputs=[refs["upload"], refs["cmd_target"]] + inputs,
                                      outputs=[refs["cmd_out"]], show_progress="hidden")
                refs["scan_button"].click(fn=scan_stream_callback, inputs=inputs, outputs=[refs["download_status"]]).then(
                    fn=None, js="() => { window.__civRefreshAll && window.__civRefreshAll(); }")
                refs["download_button"].click(fn=download_stream_callback, inputs=inputs, outputs=[refs["download_status"]]).then(
                    fn=None, js="() => { window.__civRefreshAll && window.__civRefreshAll(); }")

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
