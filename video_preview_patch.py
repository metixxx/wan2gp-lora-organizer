"""
Local MP4 preview patch for Wan2GP LoRA Organizer.
Keeps plugin.py untouched.

Changes vs. the first version
* the <video> keeps every data-* attribute of the original <img>
  (the plugin's own thumbnail logic relies on data-default-src etc.);
* '#t=0.1' on the src makes the browser draw the first frame; without it a
  non-autoplaying <video> stays BLANK (this was the 'empty first thumbnail').
* AUTOPLAY_ALL_THUMBS = False  ->  a big LoRA folder no longer starts dozens of
  videos at once: the first frame is shown and the video plays on mouse-over.
  Set it to True for the old "everything autoplays" behaviour.
"""

import os
import re

AUTOPLAY_ALL_THUMBS = False

_ATTR_RE = re.compile(r"""([\w:-]+)\s*=\s*(?:'([^']*)'|"([^"]*)")""")


def apply(plugin):
    if getattr(plugin, "_video_preview_patch_applied", False):
        return

    original_manager_preview = plugin._lora_manager_preview_url
    original_lora_list_html = plugin._lora_list_html

    def manager_preview_url(real_name, lora_dir, cache=None):
        try:
            metadata = plugin._lora_manager_metadata(real_name, lora_dir, cache)
            model_id = str(metadata.get("modelId") or "").strip()

            if model_id.isdigit():
                video_path = os.path.join(
                    os.getcwd(), "icons", "lora_previews", model_id + ".mp4"
                )
                if os.path.isfile(video_path):
                    video_url = plugin._preview_image_url(video_path)
                    if video_url:
                        return video_url
        except Exception as exc:
            print(f"[LoRA Video Preview] MP4 lookup failed: {exc}")

        return original_manager_preview(real_name, lora_dir, cache)

    def replace_video_image(match):
        img_tag = match.group(0)
        attrs = {m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3))
                 for m in _ATTR_RE.finditer(img_tag)}
        video_url = attrs.get("src", "")
        if not re.search(r"\.mp4(?:[?#].*)?$", video_url, re.IGNORECASE):
            return img_tag

        # keep data-* attributes (already HTML-escaped in the source markup)
        extra = "".join(
            f" {k}='{v}'" for k, v in attrs.items() if k.startswith("data-")
        )
        if AUTOPLAY_ALL_THUMBS:
            play = " autoplay"
        else:
            play = (" onmouseenter='this.play&&this.play().catch(function(){})'"
                    " onmouseleave='this.pause&&this.pause()'")
        return (
            f"<video class='lo-lora-thumb-img' src='{video_url}#t=0.1'{extra}{play} "
            "muted loop playsinline preload='metadata'></video>"
        )

    def lora_list_html(*args, **kwargs):
        result = original_lora_list_html(*args, **kwargs)
        if not isinstance(result, str) or ".mp4" not in result.lower():
            return result
        return re.sub(r"<img\b[^>]*>", replace_video_image, result, flags=re.IGNORECASE)

    plugin._lora_manager_preview_url = manager_preview_url
    plugin._lora_list_html = lora_list_html
    plugin._video_preview_patch_applied = True

    print("[LoRA Video Preview] Patch applied successfully.")
