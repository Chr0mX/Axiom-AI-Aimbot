# Adding another game: recoil patterns, weapon names and attachment icons

Axiom ships no per-game data (no recoil numbers, no icon artwork). You bring your own, and the importers turn it
into the files Axiom reads. This guide covers the three data sets, what is game independent and what is not, and
how to check your files before importing them.

Start from the templates:

    python tools/game_data.py init my_game          # copies docs/templates/ into a new folder

| Template (in `docs/templates/`) | Becomes | Importer |
|---|---|---|
| `weapon_profiles.template.json` | `user/weapon_profiles.json` (weapon names, aliases, recoil) | copy it, or let the first import create it |
| `recoil_trajectories.template.json` | recoil patterns inside the profile file | Other → Weapon HUD → Recoil Patterns → Import from JSON… / `tools/import_recoil_trajectories.py` |
| `attachment_pack/` (`metadata/manifest_audit.csv` + `icons/**/*.svg`) | `user/attachment_icons/` (64×64 masks + `index.json`) | Other → Weapon HUD → Attachment Icons → Build from zip… / `tools/build_attachment_templates.py` |

Check files before importing (read-only, no Qt/OpenCV needed, exit code 1 on problems):

    python tools/game_data.py check-profile weapon_profiles.json
    python tools/game_data.py check-recoil  trajectories.json --profile weapon_profiles.json
    python tools/game_data.py check-pack    my_pack.zip          # or an extracted folder

## What is game independent, and what is not

| Part | Other games |
|---|---|
| Recoil pattern format, playback, strength/scale, `weapon_profiles.json`, the importer | **Works for any game.** Only the weapon names have to match. |
| Weapon names from V1 OCR (`second_inference_mode = v1_ocr`) | **Works** if you point the OCR crop at the game's weapon-name text (`ocr_roi_coords`, or the OBS "UDP Stream (Weapon HUD)" filter + `ocr_udp_*`). Needs PaddleOCR. |
| Weapon names from the V2 ONNX HUD detector | Apex only: the shipped detector and `core/hud_categories.py` know Apex's classes. |
| Icon library builder (`Build from zip…`) and icon matcher | **Works for any pack** in the format below. |
| Reading the four attachment boxes (`core/attachment_slots.py`) | **Apex layout only for now.** Box positions (`BOX_CX/BOX_W/BOX_CY/BOX_H`, fractions of the OCR crop), the rarity hues (rare / epic / legendary) and the "lit" brightness are constants measured on Apex's HUD. A game with another layout needs those constants changed (or made configurable: not done yet). |
| Which weapon is held (`core/held_slot.py`: panel colour, bar brightness, swap-key glyph) | Apex's HUD cues. For other games, a single readable weapon name is still treated as held; with two slots it may stay "unknown" rather than guess. |

So today: recoil patterns and icon libraries are fully reusable; automatic weapon *and* attachment reading is
Apex-shaped. Recoil in another game needs a weapon name source (V1 OCR on that game's HUD) or, as a stop-gap, a
profile with a single weapon you are using.

## 1. Weapon profile (`user/weapon_profiles.json`)

Axiom reads **one** profile file. Keep one copy per game and copy the one you want over `user/weapon_profiles.json`
(no restart needed: with Recoil Pattern on, it is re-read every few seconds).

    {
      "weapons": {
        "Example Rifle": {"aliases": ["EXAMPLE RIFLE", "Ex Rifle"], "recoil": null}
      },
      "optics": {"2x Example Scope": 2}
    }

- Key = the weapon's name as it should appear. Matching ignores case and punctuation and is fuzzy for OCR text
  (0/O, 1/I, 5/S, dropped hyphens, cut-off names). It never guesses between two close names.
- `aliases`: extra spellings your OCR returns for a name it keeps misreading. Two weapons whose names are equal once
  case and punctuation are ignored will collide; `check-profile` warns about it.
- `recoil`: `null` (no compensation) or `{"pattern": [[dx, dy], ...], "interval_ms": 80, "loop": false}` in **mouse
  counts**, `+dy` pulls down. You can write it by hand or let the import fill it.
- `optics`: optic name → zoom, used to recognise optic names.

## 2. Recoil patterns (`recoil_trajectories.template.json`)

    {
      "weapons": {
        "Example Rifle": {"fire_mode": "auto", "shot_interval_ms": 100,
                          "per_shot_deltas": [[0.0, 0.8], [0.1, 0.9], ...]}
      }
    }

- `per_shot_deltas`: one `[dx, dy]` per shot, the **drift** the shot causes in your own units: `+x` right, `+y` up.
  Axiom stores the compensation `[-dx, +dy]` (mouse counts, `+y` down), so enter the drift you measured, not the
  correction. At most 400 steps per weapon, files up to 4 MiB.
- `shot_interval_ms`: time between shots (> 0).
- `fire_mode`: `auto`, `burst_3`, `burst_4`, `burst_5`, `auto_ramp`, `auto_overheat` are imported. Anything else
  (`semi`, `single`, …) is skipped: a pattern needs a held button.
- Weapon names must match a weapon in your profile file (see 1.). The importer lists unmatched and skipped weapons
  with the reason, keeps existing patterns unless you choose to replace them, and writes atomically.
- Units: whatever you measured in. After importing set **Aim → Recoil Pattern → Recoil Scale** (0.1–100) so your
  units become mouse counts at your sensitivity, then tune Strength in a real session. The per-frame cap is 60 counts.
- How you measure the drift (recording the crosshair per shot, a community dataset, …) is up to you. Axiom does not
  record patterns. Check the licence of any dataset you use.

Workflow:

    python tools/game_data.py check-recoil my_trajectories.json --profile user/weapon_profiles.json
    python tools/import_recoil_trajectories.py --source my_trajectories.json --dry-run
    python tools/import_recoil_trajectories.py --source my_trajectories.json      # or the Other-page button

More on playback (timing, scope, aim delay): `docs/RECOIL_PATTERN.md`.

## 3. Attachment icons (`attachment_pack/`)

The builder reads a **zip or a folder** with:

    metadata/manifest_audit.csv
    icons/<Category>/<name>.svg

`manifest_audit.csv` columns (a UTF-8 BOM is fine):

| Column | Required | Meaning |
|---|---|---|
| `file` | yes | the SVG's file name (also used for the output PNG name) |
| `display_name` | yes | the item's name shown to you (`Smart Detected` / Attachments line) |
| `category` | yes | folder name, e.g. `Optics`, `Magazines`, `Barrels_and_Lasers`, `Stocks_and_Shields`, `HopUps`, `Bolts` |
| `variant` | no | defaults to `standard`; several rows may share a `display_name` (rarity or colour variants) |
| `new_archive_path` | no | path of the SVG inside the pack, e.g. `icons/Optics/x.svg`; otherwise found by `file` |

Rules and limits: SVGs ≤ 512 KiB, at most 400 per pack, names without `/ \ : ..`, no `DOCTYPE`/entities. A zip is read
in memory and never extracted. Icons are rendered to **64×64 masks of their opacity**, so draw **opaque black (or any
colour) silhouettes on a transparent background**; the glyph is the opaque part, a white or filled-square background
makes every icon match every box. Unknown categories work, but the matched box is labelled with the category name
(known: Optics → Optic, Barrels_and_Lasers → Barrel, Magazines → Mag, Stocks_and_Shields → Stock, HopUps → Hop-up).

Build and use:

    python tools/game_data.py check-pack my_pack.zip
    # Other page -> Weapon HUD -> Attachment Icons -> Build from zip...     (Qt renderer, no extra install)
    # or, without the GUI:  pip install cairosvg ; python tools/build_attachment_templates.py --source my_pack.zip

The library lands in `user/attachment_icons/` (git-ignored; nothing is ever uploaded or committed). Matching is
conservative: a weak score or a near tie gives no item name, never a wrong one. Use only artwork you have the right
to use; Axiom ships none.

## Sharing a game

Please share your weapon list, trajectory JSON and a pack **manifest only** (no artwork unless its licence allows
it) in an issue or PR, with the game, resolution and sensitivity the numbers were measured at. Run all three
`check-…` commands first and paste the output.

## Not done yet

Configurable attachment-box geometry and rarity colours, a per-game profile switcher, a recorder for recoil patterns,
and V2 detector classes for other games.
