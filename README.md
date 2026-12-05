## What's New in This Fork

Enhanced Civitai integration and LoRA preview management.

<table>
  <tr>
    <td valign="top" align="center">
      <a href="docs/multi-select.png"><img src="docs/multi-select.png" width="300" alt="Ctrl+click multi-select"></a><br><sub>Multi-select</sub><br><br>
      <a href="docs/status-box.png"><img src="docs/status-box.png" width="300" alt="Check Previews, Download Missing and status box"></a><br><sub>Status box</sub>
    </td>
    <td valign="top" align="center">
      <a href="docs/info-panel.png"><img src="docs/info-panel.png" width="320" alt="Info panel with prompt and used resources"></a><br><sub>Info panel</sub>
    </td>
    <td valign="top" align="center">
      <a href="docs/right-click-menu.png"><img src="docs/right-click-menu.png" width="200" alt="Right-click menu"></a><br><sub>Right-click menu</sub>
    </td>
  </tr>
</table>

*Click an image to see it full size.*

### Civitai Previews
- Auto-download images, videos and galleries from Civitai.
- Matches the exact LoRA version via metadata, `.civitai.info` or SHA256 hash.
- **Check Previews** reports what is missing; **Download Missing** fills it for the whole folder.
- Reads local `.preview.*` files and extra preview folders; caches hashes and lookups.
- Collapsible status box with live progress.
- Setup: open the Civitai settings in the plugin, paste your Civitai API key and click **Save API Key**.

### Preview Viewer
- Browse images and videos from the thumbnail with arrows and a counter.
- Enlarge (⤢ or double-click) with saved volume.
- Info panel: prompt, negative prompt, steps, sampler, CFG, seed and model.
- Used resources: checkpoint and LoRA links, shows which LoRAs you already have, and downloads the missing ones.

### Right-Click Menu
- Open on Civitai (exact version), Enlarge, Copy trigger words.
- Open in new tab, Copy image / Copy video link, Open folder (local machine only).
- Add preview, Set / Reset default preview.
- Re-download previews, Set Civitai link, Remove wrong previews, Clear manual choice (replaced files go to `~/.wan2gp/preview_backups/`).

### Multi-Select
- Ctrl+click to select several LoRAs, then **Activate selected**.

All features are optional extensions; the original `plugin.py` is unchanged.


**Original project:** [ppc2017/wan2gp-lora-organizer](https://github.com/ppc2017/wan2gp-lora-organizer)





# LoRA Organizer

LoRA Organizer is a plugin for [Wan2GP](https://github.com/deepbeepmeep/Wan2GP).

It adds a UI that lets you organize LoRAs into groups and subgroups, store metadata, and activate LoRAs with their trigger words and strength in one click.

![LoRA Organizer Screenshot](./screenshot.png)

## Features

- Create, rename, delete, and reorder groups.
- Create nested subgroups.
- Reorder LoRAs with drag and drop.
- Sort LoRAs by name or by most used.
- Change the display name of a LoRA so long filenames can be shown with shorter, cleaner names without changing the original file.
- Store per-LoRA metadata:
  - trigger words
  - default strength
  - notes
  - URL
  - preview images
- Activate a LoRA with one click using its saved default strength, and apply its trigger words based on the selected trigger-word behavior.
- Choose how trigger words are applied:
  - add to the beginning of the prompt
  - add to the end of the prompt
  - replace the prompt with trigger words from all activated LoRAs
  - do not add trigger words
- Automatically detect Wan 2.2 high/low LoRAs and assign `1;0` as the default strength for high LoRAs and `0;1` for low LoRAs.
- Activate matched Wan 2.2 high/low LoRA pairs with one click when available.
- Clear all activated LoRAs and restore them if needed.
- Optionally remove trigger words from the prompt when deactivating LoRAs.
- Display LoRAs in:
  - vertical list view
  - horizontal list view
  - thumbnail view
- Use preview images as LoRA thumbnails in thumbnail view.
- Cycle thumbnail preview images when hovering, auto-cycle them, or keep them static.
- Activated-LoRAs control that shows activated LoRAs and strengths in one place and allows to edit strengths inline, deactivate or reorder activated LoRAs.
- Place LoRA Organizer:
  - in the LoRA tab
  - below the prompt in the main tab
  - in its own tab

## Installation

1. Open the `Plugins` tab in Wan2GP.
2. In the `Discover & Install` section on the right side, find `LoRA Organizer`.
3. Click `Install`.
4. Restart Wan2GP if needed.

## How It Works

The plugin can be shown:

- in the LoRA tab
- below the prompt in the main tab
- in its own tab

Inside it you can:

- browse groups and subgroups
- browse LoRAs in the selected group
- manage group structure
- manage LoRA metadata
- activate LoRAs directly from the organizer
- manage activated LoRAs from the custom activated-LoRAs list

## Metadata

Each LoRA can store:

- Display Name
- Trigger Words
- Default Strength
- Info / Notes
- LoRA Source URL
- Preview Images

Metadata fields are editable. When you change a field, `Save Changes` and `Cancel` appear.

Preview images are stored in the plugin data folder under `data/images/<model>/...`.
The first preview image is used as the LoRA thumbnail in thumbnail view.

## Data Storage

The plugin stores its data in JSON files in the plugin folder for the active LoRA folder/model context.

This includes:

- groups and subgroups
- group order
- LoRA order
- metadata
- preview image order
- usage counts
- plugin settings

The LoRA files themselves are not modified.

## Status

Current plugin version: `1.21`
