
from . import plugin as _plugin

# Existing video preview patch
from .video_preview_patch import apply as _apply_video_preview_patch

try:
    _apply_video_preview_patch(_plugin)
    print("[LoRA Organizer] Video preview patch applied.")
except Exception as exc:
    print(f"[LoRA Organizer] Video preview patch failed: {exc}")


# Civitai preview downloader patch
try:
    from . import civitai_preview_downloader

    civitai_preview_downloader.apply(_plugin)
    print("[Civitai Preview] Downloader patch applied.")
except Exception as exc:
    print(f"[Civitai Preview] Patch activation failed: {exc}")
