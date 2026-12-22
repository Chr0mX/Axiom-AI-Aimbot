"""Web Control settings — generic Config field read/write for the tabs that
mirror a Qt GUI settings page (Model/Capture/Inference so far), plus a
handful of tab-specific reads/actions that aren't plain Config fields.

Deliberately a separate module from app_controller.py: everything in
app_controller.py is a boundary "a Qt slot and a web route both call into"
(see its own module docstring) — nothing here is ever called by a Qt slot,
it exists purely so the Web Control client can offer the same settings the
Qt GUI pages do. Splitting it out keeps that "shared boundary" framing
honest in app_controller.py rather than diluting it with web-only code.

Field names/ranges/descriptions in _SCHEMA below were copied by hand from
reading model_page.py/capture_page.py/inference_page.py — not imported at
runtime. Those are Qt GUI files (PyQt6/qfluentwidgets); importing one here
would drag that whole dependency chain into the web control server, which
has been kept Qt-free since milestone 1 specifically so it stays testable
without Windows deps. Every field name was cross-checked against
Config._FIELD_MAP/__init__ in core/config.py before being added here — a
typo'd setattr() wouldn't raise, it would just silently create a fresh
unpersisted attribute on Config, so getting the name right here matters.

Two generic routes (see web_control_server.py) cover every field in
_SCHEMA instead of one dedicated route per field:
  - get_tab_settings(config, tab)            -> GET  /api/settings/{tab}
  - apply_tab_settings(config, tab, updates)  -> POST /api/settings/{tab}

Every "int"/"float" field's min/max (and its optional display "scale") are
expressed in the same units the GUI's own slider already uses — e.g.
detect_interval is stored on Config in seconds, but the GUI slider (and
this schema, via scale=1000) shows/edits it in milliseconds. This keeps the
web client's fields numerically identical to what the Qt page shows,
without needing every value to also be renamed. Two optional keys cover a
displayed value that isn't a plain multiple of the stored one: "attr" names
the Config attribute when it differs from the schema key, and "reciprocal"
shows 1/stored — capture_fps_limit is screenshot_interval (seconds per
capture) shown as captures per second.

Coupled writes the GUI does as a single action (e.g. picking an NDI source
also sets ndi_force_reconnect=True; picking a game profile also sets
hud_roi_coords from game.json) are just two keys in one POST body from the
client's side — it already has both values in hand from a separate fetch
(get_game_profiles()/get_ndi_sources() below) — so no server-side "decide"
logic is needed here the way set_always_aim()/request_model_change() need
it in app_controller.py.
"""
from __future__ import annotations

import json
import logging
import math
import os
import socket

logger = logging.getLogger(__name__)

# .../src/core/web_control_settings.py -> .../src/core -> .../src -> repo root.
# Same derivation as app_controller.py's project_root.
_this_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.dirname(_this_dir)
project_root = os.path.dirname(_src_dir)


# ---------------------------------------------------------------------------
# Generic tab-settings schema
# ---------------------------------------------------------------------------

_SCHEMA: dict[str, dict[str, dict]] = {
    "model": {
        "hud_game": {"type": "str"},
        "hud_roi_coords": {"type": "str"},
        "hud_model_path": {"type": "str"},
    },
    "capture": {
        "screenshot_method": {"type": "choice", "choices": ["mss", "dxcam", "uvc", "ndi", "udp"]},
        # screenshot_interval shown as FPS (1/seconds), like the Qt page.
        "capture_fps_limit": {"type": "int", "attr": "screenshot_interval", "reciprocal": True,
                              "min": 10, "max": 1000},
        # The desktop Preview group: the side-panel stream, cropping it to the detection region, keeping the pop-out on
        # top, and its frame-rate cap (0 = uncapped).
        "uvc_show_window": {"type": "bool"},
        "preview_crop_to_detection": {"type": "bool"},
        "uvc_always_on_top": {"type": "bool"},
        "preview_fps_cap": {"type": "choice", "choices": [0, 30, 60]},
        "uvc_capture_method": {"type": "choice", "choices": ["msmf", "dshow", "any"]},
        # One choice replaces the two switches below in the UI (core/uvc_engine.py); the two
        # persisted fields stay writable here as API aliases for existing scripts.
        "uvc_engine": {"type": "choice", "choices": ["opencv", "native", "ffmpeg"], "derived": "uvc_engine"},
        "uvc_dshow_backend": {"type": "choice", "choices": ["v1", "v2"]},
        "uvc_ffmpeg_enabled": {"type": "bool"},
        "uvc_device_index": {"type": "int"},
        "uvc_width": {"type": "int"},
        "uvc_height": {"type": "int"},
        "uvc_fps": {"type": "int"},
        "uvc_video_format": {"type": "choice", "choices": ["mjpeg", "yuy2", "nv12", "yuv420p"]},
        "uvc_crop_mode": {"type": "choice", "choices": ["dynamic", "fixed"]},
        # uvc_ffmpeg_path is deliberately absent: it names an executable the
        # app launches (as admin), so it is only settable from the desktop
        # Capture page — same reason config_manager excludes it from snapshots.
        "ndi_source_name": {"type": "str"},
        "ndi_force_reconnect": {"type": "bool"},
        "ndi_bandwidth": {"type": "choice", "choices": ["highest", "lowest"]},
        "udp_bind_ip": {"type": "str"},
        "udp_bind_port": {"type": "int", "min": 1, "max": 65535},
        "udp_force_restart": {"type": "bool"},
        # Dedicated HUD UDP stream (capture_page.py's UDP group) — used when
        # the main UDP crop excludes the HUD strip. Defaults match Config.
        "hud_udp_enabled": {"type": "bool"},
        "hud_udp_bind_ip": {"type": "str"},
        "hud_udp_bind_port": {"type": "int", "min": 1, "max": 65535},
        # Dedicated OCR1 UDP stream (OBS "UDP Stream (Weapon HUD)" filter).
        "ocr_udp_enabled": {"type": "bool"},
        "ocr_udp_bind_ip": {"type": "str"},
        "ocr_udp_bind_port": {"type": "int", "min": 1, "max": 65535},
        "second_inference_fps": {"type": "int", "min": 1, "max": 10},
    },
    "inference": {
        "fov_size": {"type": "int", "min": 50, "max": 500},
        "fov_height": {"type": "int", "min": 50, "max": 500},
        "fov_follow_mouse": {"type": "bool"},
        "fov_circle_filter_enabled": {"type": "bool"},
        # One choice replaces the switch + mode in the UI (core/fov_mode.py); the two persisted fields
        # stay writable here as API aliases for existing scripts.
        "fov_mode": {"type": "choice", "choices": ["off", "fixed", "adaptive", "dynamic", "anchor"], "derived": "fov_mode"},
        "fov_reduce_on_target_enabled": {"type": "bool"},
        "fov_min_size_pct": {"type": "float", "min": 1, "max": 100},
        "fov_min_size_duration": {"type": "float", "min": 0.0, "max": 10.0},
        # FOV Mode / Advanced FOV (inference_page.py); the lock timing settings are on the aim tab
        "fov_shrink_mode": {"type": "choice", "choices": ["fixed", "adaptive", "dynamic", "anchor"]},
        # Anchor FOV (inference_page.py's Anchor FOV groups; core/anchor_fov.py)
        "afov_source": {"type": "choice", "choices": ["detection", "tracker", "manual"]},
        # "custom" is still accepted from old scripts and normalised to "center" after the write
        # (_post_apply); it was the centre with only the offsets deciding, i.e. the same thing.
        "afov_position": {"type": "choice", "choices": ["center", "top", "bottom", "custom"]},
        "afov_offset_x": {"type": "int", "min": -1000, "max": 1000},
        "afov_offset_y": {"type": "int", "min": -1000, "max": 1000},
        "afov_follow_speed": {"type": "float", "min": 1, "max": 100},
        "afov_smart_tracking": {"type": "bool"},
        "afov_lost_behavior": {"type": "choice", "choices": ["hold", "return", "search"]},
        "afov_search_radius_pct": {"type": "int", "min": 100, "max": 400},
        "afov_radius_mode": {"type": "choice", "choices": ["distance", "fixed"]},
        "fov_radius_mode": {"type": "choice", "choices": ["distance", "fixed"]},
        "fov_shrink_start": {"type": "float", "scale": 100.0, "min": 0, "max": 200},
        "fov_expand_end": {"type": "float", "scale": 100.0, "min": 5, "max": 200},
        "afov_shrink_start": {"type": "float", "scale": 100.0, "min": 0, "max": 200},
        "afov_expand_end": {"type": "float", "scale": 100.0, "min": 5, "max": 200},
        "fov_dynamic_safeguards": {"type": "bool"},
        # Anchor Box Prediction (inference_page.py: switch, FOV horizon, FOV influence; the estimator tuning
        # is on the Aim tab; core/anchor_prediction.py)
        "anchor_enabled": {"type": "bool"},
        "anchor_horizon_ms": {"type": "float", "min": 20, "max": 500},
        "anchor_fov_influence_adaptive": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "anchor_fov_influence_dynamic": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "fov_recovery_duration_ms": {"type": "int", "min": 0, "max": 3000},
        "fov_retention_enabled": {"type": "bool"},
        "fov_retention_pct": {"type": "float", "min": 100, "max": 400},
        "detect_range_size": {"type": "int", "min": 100, "max": 1080},
        "detect_interval": {"type": "float", "scale": 1000.0, "min": 1, "max": 100},
        "min_confidence": {"type": "float", "scale": 100.0, "min": 1, "max": 100},
        "detect_semantic_filter_enabled": {"type": "bool"},
        # Which detected classes count as a target at all ([] = every class). The page lists the loaded model's
        # classes from the "target_class_names" extra, like the Qt Target Classes selector.
        "aim_target_class_ids": {"type": "int_list", "min": 0, "max": 9999, "max_len": 64},
        # One choice replaces both switches in the UI (core/detect_mode.py); the two persisted fields
        # stay writable here as API aliases for existing scripts.
        "detect_mode": {"type": "choice", "choices": ["full", "reduced", "stop"], "derived": "detect_mode"},
        "keep_detecting": {"type": "bool"},
        "idle_detect_enabled": {"type": "bool"},
        "single_target_mode": {"type": "bool"},   # alias; the control now lives on the Trigger tab
        # Performance group (Qt: Other page). Values mirror core/perf_tuning.SWITCH_INTERVAL_CHOICES_MS.
        "switch_interval_ms": {"type": "choice", "choices": [0, 2, 1, 0.5]},
        "gpu_preprocess_enabled": {"type": "bool"},
        # The GUI's own slider ticks in raw ints 5-100 internally but labels
        # itself "v/10" (a SliderLabelCard quirk) — expose the human value
        # (0.5-10.0) directly here instead of replicating that internal
        # raw-int convention, since a plain number input has no separate
        # label to carry the /10 translation the GUI's format_func provides.
        # Weapon Detection Method (inference_page.py) — off / OCR / ONNX HUD.
        "second_inference_mode": {
            "type": "choice",
            "choices": ["off", "v1_ocr", "v2_onnx"],
        },
    },
    "aim": {
        "aim_part": {"type": "choice", "choices": ["head", "body", "custom"]},
        # Setting mouse_move_method to makcu / vigem_network also sets mouse_click_method to the same
        # backend, server-side (core/aim_coupling.py, _post_apply) — the Qt Aim page uses the same rule.
        "mouse_move_method": {"type": "choice", "choices": ["ddxoft", "mouse_event", "sendinput", "arduino", "makcu", "xbox", "vigem_network"]},
        "mouse_click_method": {"type": "str"},
        "aim_start_delay_ms": {"type": "int", "min": 0, "max": 1000},
        "pid_unsafe_mode": {"type": "bool"},
        "pid_time_normalize": {"type": "bool"},
        # Effective safe range is 0.0-0.5 unless pid_unsafe_mode is on (up to
        # 1.0) — the GUI enforces this by capping slider travel and clamping
        # pid_kp_x/y down to 0.5 when Unsafe Mode is turned off. This schema
        # always allows the full 0.0-1.0 range; the clamp-on-disable is done
        # client-side (same reasoning as the mouse_click_method note above).
        "pid_kp_x": {"type": "float", "min": 0.0, "max": 1.0},
        "pid_ki_x": {"type": "float", "min": 0.0, "max": 1.0},
        "pid_kd_x": {"type": "float", "min": 0.0, "max": 1.0},
        "pid_kp_y": {"type": "float", "min": 0.0, "max": 1.0},
        "pid_ki_y": {"type": "float", "min": 0.0, "max": 1.0},
        "pid_kd_y": {"type": "float", "min": 0.0, "max": 1.0},
        "max_move_per_frame_px": {"type": "float", "min": 0, "max": 500},
        "aim_y_reduce_enabled": {"type": "bool"},
        "aim_y_reduce_delay": {"type": "float", "min": 0.0, "max": 5.0},
        "aim_y_reduce_floor": {"type": "float", "min": 0.0, "max": 1.0},
        "aim_y_reduce_ramp": {"type": "float", "min": 0.0, "max": 2.0},
        "aim_y_reduce_settle_px": {"type": "float", "min": 0, "max": 50},
        "aim_y_vel_restore_px_s": {"type": "float", "min": 0, "max": 500},
        # Humanization fields live on config.humanization (its own
        # HumanizationConfig dataclass), reached via the dotted-path
        # mechanism in _get_nested()/_set_nested() above.
        "humanization.enabled": {"type": "bool"},
        # Desktop Aim page shows Intensity as 0–100%; Config stores 0.0–1.0.
        "humanization.intensity": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "humanization.micro_jitter_enabled": {"type": "bool"},
        "humanization.micro_jitter_base": {"type": "float", "min": 0.0, "max": 2.0},
        "humanization.micro_jitter_scale": {"type": "float", "scale": 100.0, "min": 0.0, "max": 20.0},
        "humanization.micro_jitter_idle_enabled": {"type": "bool"},
        "humanization.motion_variation_enabled": {"type": "bool"},
        "humanization.motion_variation_range": {"type": "float", "scale": 100.0, "min": 0.0, "max": 20.0},
        "humanization.speed_shaping_enabled": {"type": "bool"},
        "humanization.speed_shaping_low": {"type": "float", "min": 0.0, "max": 20.0},
        "humanization.speed_shaping_high": {"type": "float", "min": 0.0, "max": 50.0},
        "humanization.speed_shaping_low_factor": {"type": "float", "min": 0.0, "max": 1.0},
        "target_priority_mode": {"type": "choice", "choices": ["distance", "confidence", "composite"]},
        "target_priority_confidence_weight": {"type": "float", "scale": 100.0, "min": 0.0, "max": 100.0},
        # Target proximity analysis (aim_page.py's Target Priority group; core/target_relations.py)
        "proximity_enabled": {"type": "bool"},
        "proximity_strength": {"type": "int", "min": 0, "max": 100},
        "proximity_compete_pct": {"type": "int", "min": 100, "max": 300},
        "proximity_dwell_ms": {"type": "int", "min": 40, "max": 500},
        "prediction_enabled": {"type": "bool"},
        "prediction_horizon_ms": {"type": "float", "min": 5, "max": 50},
        "prediction_max_velocity": {"type": "float", "min": 300, "max": 8000},
        "prediction_history_len": {"type": "int", "min": 2, "max": 6},
        # Anchor Estimator (aim_page.py): used by the Inference tab's Box Prediction (FOV layer).
        # "disabled" and "linear" are retired (the master switch / Acceleration 0 cover them); they are
        # still accepted from old scripts and folded by config.migrate_anchor_settings() in _post_apply.
        "anchor_mode": {"type": "choice", "choices": ["velocity_accel", "smoothed", "adaptive", "linear", "disabled"]},
        "anchor_strength": {"type": "float", "scale": 100.0, "min": 0, "max": 150},
        "anchor_velocity_smoothing": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "anchor_accel_comp": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "anchor_confidence_threshold": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "anchor_history_len": {"type": "int", "min": 4, "max": 12},
        "anchor_max_distance_pct": {"type": "float", "min": 0, "max": 100},
        "prediction_adaptive_lead": {"type": "bool"},
        "prediction_capture_timestamps": {"type": "bool"},
        "prediction_lsq_fit": {"type": "bool"},
        "prediction_accel_comp": {"type": "int", "min": 0, "max": 100},
        # Recoil pattern (aim_page.py's Recoil Pattern group; core/recoil_pattern.py)
        "recoil_enabled": {"type": "bool"},
        "recoil_strength": {"type": "int", "min": 0, "max": 200},
        "recoil_scale": {"type": "float", "min": 0.1, "max": 100},
        "recoil_without_target": {"type": "bool"},
        "recoil_on_target": {"type": "bool"},
        "prediction_velocity_deadzone_px_s": {"type": "float", "min": 0, "max": 300},
        "aim_ema_smoothing_enabled": {"type": "bool"},
        "aim_ema_smoothing": {"type": "float", "scale": 100.0, "min": 1.0, "max": 100.0},
        "aim_x_offset_frac": {"type": "float", "scale": 100.0, "min": -100.0, "max": 100.0},
        "aim_y_offset_frac": {"type": "float", "scale": 100.0, "min": -100.0, "max": 100.0},
        "sticky_lock_enabled": {"type": "bool"},
        "lock_persistence_ms": {"type": "int", "min": 0, "max": 2000},
        "min_lock_duration_ms": {"type": "int", "min": 0, "max": 2000},
        "tracking_confidence": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "target_switch_threshold": {"type": "float", "scale": 100.0, "min": 0, "max": 100},
        "reacquire_radius_px": {"type": "int", "min": 0, "max": 1000},
        "lost_target_timeout_ms": {"type": "int", "min": 0, "max": 10000},
        "kalman_enabled": {"type": "bool"},
        "kalman_process_noise": {"type": "float", "min": 0.01, "max": 1.0},
        "kalman_measurement_noise": {"type": "float", "min": 0.01, "max": 1.0},
        "cam_motion_comp_enabled": {"type": "bool"},
        "aim_custom_y_pct": {"type": "float", "min": 0, "max": 100},
        "aim_custom_snap_enabled": {"type": "bool"},
        "aim_custom_snap_glide_ms": {"type": "int", "min": 0, "max": 1000},
        "aim_custom_snap_inset_px": {"type": "int", "min": 0, "max": 100},
        "aim_arc_enabled": {"type": "bool"},
        "aim_arc_max_angle_deg": {"type": "float", "min": 0, "max": 45},
        "aim_arc_side": {"type": "choice", "choices": ["random", "left", "right", "alternate"]},
        "aim_arc_min_distance_px": {"type": "int", "min": 0, "max": 500},
        "head_width_ratio": {"type": "float", "scale": 100.0, "min": 10.0, "max": 100.0},
        "head_height_ratio": {"type": "float", "scale": 100.0, "min": 10.0, "max": 100.0},
        "body_width_ratio": {"type": "float", "scale": 100.0, "min": 10.0, "max": 100.0},
        "aim_adaptive_ratio_enabled": {"type": "bool"},
        "aim_adaptive_ratio_ref_h": {"type": "float", "min": 20, "max": 200},
        "aim_posture_aware_enabled": {"type": "bool"},
        "aim_crouch_aspect_threshold": {"type": "float", "min": 0.80, "max": 2.00},
    },
    "keys": {
        # AimKeys[0]/[1]/[2] double as "Aim Key 1/2/3" (non-MAKCU mode) and
        # "Inference" (MAKCU mode, index 0 only) — same underlying field the
        # GUI itself reuses across both presentations. VK codes are plain
        # ints here (no choice validation against the whole VK table): the
        # web client only offers a <select> populated from
        # GET /api/vk_options, so a normal client can't send an invalid
        # one, and any other int just falls back to a hex label.
        "AimKeys.0": {"type": "int"},
        "AimKeys.1": {"type": "int"},
        "AimKeys.2": {"type": "int"},
        "aim_toggle_key": {"type": "int"},
        "auto_fire_key": {"type": "int"},
        "auto_fire_key2": {"type": "int"},
        "makcu_com_port": {"type": "str"},
        "makcu_baud_rate": {"type": "choice", "choices": [115200, 460800, 1000000, 2000000, 4000000]},
        "makcu_aim_button": {"type": "choice", "choices": ["lmb", "rmb", "mmb", "off"]},
        "makcu_aim_mode": {"type": "choice", "choices": ["hold", "toggle"]},
        "makcu_disengage_delay": {"type": "float", "min": 0.0, "max": 20.0},
        # Always Aim Button/Mode (makcu_always_aim_button/_mode) — optional
        # side-button activation of Always Aim, independent of the plain
        # always_aim checkbox (see the "trigger" tab's own inference schema).
        # Mirrors keys_page.py's _MAKCU_ALWAYS_AIM_OPTIONS.
        "makcu_always_aim_button": {"type": "choice", "choices": ["off", "lmb", "rmb", "mmb", "side1", "side2"]},
        "makcu_always_aim_mode": {"type": "choice", "choices": ["hold", "toggle"]},
        # Connection transport. Changing it doesn't reconnect by itself — the
        # MAKCU Connect toggle does, same as makcu_com_port.
        "makcu_connection": {"type": "choice", "choices": ["serial", "udp"]},
        "makcu_udp_host": {"type": "str"},
        "makcu_udp_port": {"type": "int", "min": 1, "max": 65535},
        # Applied to the device by ai_loop.py's _sync_makcu_features() within
        # one method-check interval (and by keys_page.py immediately).
        "makcu_device_hotkeys": {"type": "bool"},
        "makcu_lock_physical_move": {"type": "bool"},
        "makcu_mouse_spread_enabled": {"type": "bool"},
        "makcu_mouse_spread": {"type": "int", "min": 0, "max": 100},
        # ViGEm Network
        "vigem_net_host": {"type": "str"},
        "vigem_net_port": {"type": "int", "min": 1, "max": 65535},
        # A credential: write-only over the API (GET never returns it, an empty write keeps the stored one),
        # so it cannot be read back by anyone who only holds the page / a screenshot of its response.
        "vigem_net_token": {"type": "str", "write_only": True},
        "vigem_net_sensitivity": {"type": "float", "min": 0.1, "max": 10.0},
        "vigem_net_input_deadzone": {"type": "float", "min": 0.0, "max": 0.5},
        "vigem_net_game_deadzone": {"type": "float", "min": 0.0, "max": 0.5},
        "vigem_net_release_ms": {"type": "int", "min": 10, "max": 500},
        # Remote mouse buttons: pushed back by GamepadEnhancer on the ViGEm Network connection above
        "remote_btn_enabled": {"type": "bool"},
        "remote_aim_button": {"type": "choice", "choices": ["off", "lmb", "rmb", "mmb", "side1", "side2"]},
    },
    "visuals": {
        # The global "Show advanced settings" switch (also read from /api/status so the sidebar switch
        # follows the Qt one live). A UI preference: never part of presets or full-config snapshots.
        "show_advanced_settings": {"type": "bool"},
        "show_fov": {"type": "bool"},
        "show_boxes": {"type": "bool"},
        "box_full_rect": {"type": "bool"},
        "box_line_thickness": {"type": "int", "min": 0, "max": 10},
        "box_corner_length_pct": {"type": "int", "min": 0, "max": 50},
        # Line widths (px) of the FOV / Detection Range / Tracer Line / Predicted Aim Point.
        "fov_line_thickness": {"type": "int", "min": 1, "max": 10},
        "detect_range_line_thickness": {"type": "int", "min": 1, "max": 10},
        "tracer_line_thickness": {"type": "int", "min": 1, "max": 10},
        "aim_marker_line_thickness": {"type": "int", "min": 1, "max": 10},
        "show_confidence": {"type": "bool"},
        "show_detect_range": {"type": "bool"},
        "show_tracer_line": {"type": "bool"},
        "tracer_from_bottom": {"type": "bool"},
        "box_color_theme": {"type": "choice", "choices": ["default", "cyan", "red", "yellow", "white", "purple"]},
        "chroma_box_speed": {"type": "int", "min": 0, "max": 20},
        "show_status_panel": {"type": "bool"},
        "status_panel_show_auto_aim": {"type": "bool"},
        "status_panel_show_aim_toggle": {"type": "bool"},
        "status_panel_show_preset_config": {"type": "bool"},
        "status_panel_show_model": {"type": "bool"},
        "status_panel_show_mouse_move": {"type": "bool"},
        "status_panel_show_mouse_click": {"type": "bool"},
        "status_panel_show_screenshot_method": {"type": "bool"},
        "status_panel_show_screenshot_fps": {"type": "bool"},
        "status_panel_show_detection_fps": {"type": "bool"},
        "status_panel_show_gpu": {"type": "bool"},
        "status_panel_gpu_temp": {"type": "bool"},
        "status_panel_gpu_hotspot": {"type": "bool"},
        "status_panel_gpu_util": {"type": "bool"},
        "status_panel_gpu_vram": {"type": "bool"},
        "status_panel_gpu_fan": {"type": "bool"},
        "status_panel_gpu_core_clock": {"type": "bool"},
        "status_panel_gpu_mem_clock": {"type": "bool"},
        "status_panel_gpu_power": {"type": "bool"},
        "status_panel_gpu_voltage": {"type": "bool"},
        "status_panel_gpu_interval_ms": {"type": "int", "min": 250, "max": 5000},
        "show_aim_prediction_marker": {"type": "bool"},
        "show_anchor_debug": {"type": "bool"},
        "show_target_link": {"type": "bool"},
        "show_stick_gauge": {"type": "bool"},
        # Visual debug (core/visual_debug.py): read-only overlays, all off by default.
        "debug_visuals_enabled": {"type": "bool"},
        "debug_guides": {"type": "bool"},
        "debug_readout": {"type": "bool"},
        "debug_raw_vs_final": {"type": "bool"},
        "debug_labels": {"type": "bool"},
        "debug_timing": {"type": "bool"},
        "debug_legend": {"type": "bool"},
        "debug_opacity": {"type": "int", "min": 20, "max": 100},
        "show_crosshair": {"type": "bool"},
        "crosshair_style": {"type": "choice", "choices": ["dot", "cross"]},
        "crosshair_size": {"type": "int", "min": 1, "max": 20},
        "crosshair_color_r": {"type": "int", "min": 0, "max": 255},
        "crosshair_color_g": {"type": "int", "min": 0, "max": 255},
        "crosshair_color_b": {"type": "int", "min": 0, "max": 255},
        "enable_acrylic": {"type": "bool"},
        "acrylic_window_alpha": {"type": "int", "min": 60, "max": 255},
        # web_esp_enabled is deliberately NOT a plain schema field here — a
        # bare Config write wouldn't actually start/stop the real esp_server
        # the way visuals_page.py's own toggle does (see set_web_esp_enabled()
        # in app_controller.py), so it's a dedicated action route instead,
        # same reasoning as always_aim.
        "web_esp_http_port": {"type": "int", "min": 1024, "max": 65535},
        "web_esp_ws_port": {"type": "int", "min": 1024, "max": 65535},
        "web_esp_fps": {"type": "int", "min": 15, "max": 240},
    },
    "trigger": {
        "auto_fire_target_part": {"type": "choice", "choices": ["head", "body", "both"]},
        # always_auto_fire no longer rewrites idle_detect_enabled: ai_loop already ignores the
        # reduced detection rate while it is on (core/detect_mode.py).
        "always_auto_fire": {"type": "bool"},
        # Moved here from the Inference tab (it only narrows what auto-fire and the preview see);
        # the "inference" entry stays as an API alias for existing scripts.
        "single_target_mode": {"type": "bool"},
        # A second, independently-validated entry for the same
        # mouse_click_method Config field the "aim" tab's schema already
        # exposes (as a looser, unrestricted "str" — see that entry's own
        # comment) — trigger_page.py's own combo only offers these 6
        # choices, so this tab's POST validates against that narrower list
        # instead. Two schema entries mapping to one flat attribute is
        # harmless: get_tab_settings()/apply_tab_settings() have no
        # cross-tab awareness of each other, exactly as if two separate Qt
        # pages both had a control bound to the same Config field.
        "mouse_click_method": {
            "type": "choice",
            "choices": ["mouse_event", "sendinput", "ddxoft", "arduino", "makcu", "xbox", "vigem_network"],
        },
        "auto_fire_delay": {"type": "float", "min": 0.0, "max": 2.0},
        "auto_fire_interval": {"type": "float", "min": 0.01, "max": 1.0},
        "auto_fire_spray": {"type": "bool"},
    },
    "convert": {
        # Only the FP16 default is a plain persisted Config field (pre-
        # populates the toggle, mirroring ConvertPage.setConfig()) — the
        # model to build and the workspace budget are one-shot parameters
        # to the /api/control/convert action below, not persisted settings
        # of their own, matching convert_page.py's own workspaceCombo
        # (never written back to Config either).
        "trt_fp16_enabled": {"type": "bool"},
    },
}

TABS = tuple(_SCHEMA.keys())


def _path_part(obj, part: str):
    """One segment of a dotted field path — a plain attribute name, or an
    all-digit segment addressing a list index (e.g. "AimKeys.0" reaches
    config.AimKeys[0]). Returns None if obj is None or the segment doesn't
    resolve (missing attribute / out-of-range index)."""
    if obj is None:
        return None
    if part.isdigit():
        try:
            return obj[int(part)]
        except (IndexError, TypeError, KeyError):
            return None
    return getattr(obj, part, None)


def _get_nested(config, dotted_field: str):
    """Resolve a "."-separated field path against config — e.g.
    "humanization.intensity" reads config.humanization.intensity,
    "AimKeys.0" reads config.AimKeys[0]. A plain field with no "." behaves
    exactly like a bare getattr(config, field, None) (the loop below runs
    zero iterations for a single-segment path)."""
    parts = dotted_field.split(".")
    obj = config
    for p in parts[:-1]:
        obj = _path_part(obj, p)
        if obj is None:
            return None
    return _path_part(obj, parts[-1])


def _set_nested(config, dotted_field: str, value) -> bool:
    """Write to the same path _get_nested() reads. Returns False (without
    raising) if an intermediate segment doesn't resolve — e.g. writing
    "AimKeys.5" when AimKeys only has 3 elements."""
    parts = dotted_field.split(".")
    obj = config
    for p in parts[:-1]:
        obj = _path_part(obj, p)
        if obj is None:
            return False
    last = parts[-1]
    if last.isdigit():
        try:
            obj[int(last)] = value
            return True
        except (IndexError, TypeError):
            return False
    setattr(obj, last, value)
    return True


# Derived fields: one displayed choice that maps onto several persisted fields. A schema entry
# names its pair here via "derived"; reads call the getter, writes call the setter, and both
# stay in step with the Qt pages because they share the same pure helper modules.
def _uvc_engine_get(config):
    from .uvc_engine import saved_engine
    return saved_engine(config)


def _uvc_engine_set(config, value):
    from .uvc_engine import apply_engine
    apply_engine(config, value)


def _detect_mode_get(config):
    from .detect_mode import mode_from_config
    return mode_from_config(config)


def _detect_mode_set(config, value):
    from .detect_mode import apply_mode
    apply_mode(config, value)


def _fov_mode_get(config):
    from .fov_mode import mode_from_config
    return mode_from_config(config)


def _fov_mode_set(config, value):
    from .fov_mode import apply_mode
    apply_mode(config, value)


_DERIVED = {
    "fov_mode": (_fov_mode_get, _fov_mode_set),
    "uvc_engine": (_uvc_engine_get, _uvc_engine_set),
    "detect_mode": (_detect_mode_get, _detect_mode_set),
}


def ndi_runtime_available() -> bool:
    """Whether the NDI runtime (cyndilib) can be imported on this machine."""
    try:
        import importlib.util
        return importlib.util.find_spec("cyndilib") is not None
    except (ImportError, ValueError):
        return False


def parse_int_list(value, lo: int, hi: int, max_len: int):
    """A JSON array of whole numbers in [lo, hi] -> list (duplicates dropped, order kept); None when it is not one.

    Booleans, text, nested lists, NaN/infinity and out-of-range numbers are all "not one" (the request is refused,
    nothing is written)."""
    if not isinstance(value, (list, tuple)) or len(value) > max_len:
        return None
    out: list = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        if isinstance(item, float) and (not math.isfinite(item) or item != int(item)):
            return None
        number = int(item)
        if number < lo or number > hi:
            return None
        if number not in out:
            out.append(number)
    return out


def class_name_list(names) -> list:
    """``[{"id": 0, "name": "enemy"}, ...]`` for a model with at least two named classes, else []."""
    if not isinstance(names, dict) or len(names) < 2:
        return []
    out = []
    for key in sorted(names, key=lambda k: int(k)):
        try:
            out.append({"id": int(key), "name": str(names[key])})
        except (TypeError, ValueError):
            continue
    return out if len(out) >= 2 else []


def get_tab_settings(config, tab: str) -> dict:
    """Read every field in _SCHEMA[tab] off config, in display units.

    Field names may be dotted/indexed paths (see _get_nested()) for values
    that don't live directly on Config — e.g. "humanization.intensity"
    (Config.humanization is its own HumanizationConfig dataclass) or
    "AimKeys.0" (Config.AimKeys is a list[int]).

    Unknown tab -> {}. capture also gets two extra, non-schema keys
    (system_ip, bind_ip_options) computed from get_local_ips() below, since
    the GUI's Bind IP combo/System IP label are derived facts, not stored
    Config fields.
    """
    schema = _SCHEMA.get(tab)
    if schema is None:
        return {}

    result: dict = {}
    for field, spec in schema.items():
        if spec.get("write_only"):
            result[field] = ""
            continue
        if spec.get("derived"):
            raw = _DERIVED[spec["derived"]][0](config)
        else:
            raw = _get_nested(config, spec.get("attr", field))
        ftype = spec["type"]
        if spec.get("reciprocal") and raw is not None:
            raw = 1.0 / float(raw) if float(raw) > 0 else None
        if raw is None:
            result[field] = None
        elif ftype == "bool":
            result[field] = bool(raw)
        elif ftype == "int_list":
            result[field] = [int(v) for v in raw] if isinstance(raw, (list, tuple)) else []
        elif ftype in ("int", "float"):
            scale = spec.get("scale", 1.0)
            value = float(raw) * scale
            if scale != 1.0:
                value = round(value, 6)          # 0.3 * 100 must read 30.0, not 30.000000000000004
            result[field] = int(round(value)) if ftype == "int" else value
        else:  # "str" / "choice"
            result[field] = raw

    if tab == "capture":
        ips = get_local_ips()
        result["system_ip"] = ", ".join(ips) if ips else "—"
        result["bind_ip_options"] = ["0.0.0.0"] + ips
        # Read-only "actual negotiated" readouts — published by the live
        # capture backend itself (UVCCapture.__init__/NDICapture), not
        # user-settable, so they live here as extra keys rather than in
        # _SCHEMA (which apply_tab_settings() would then accept writes to).
        result["uvc_actual_width"] = int(getattr(config, "uvc_actual_width", 0) or 0)
        result["uvc_actual_height"] = int(getattr(config, "uvc_actual_height", 0) or 0)
        result["uvc_actual_fps"] = float(getattr(config, "uvc_actual_fps", 0.0) or 0.0)
        result["ndi_width"] = int(getattr(config, "ndi_width", 0) or 0)
        result["ndi_height"] = int(getattr(config, "ndi_height", 0) or 0)
        result["ndi_source_nominal_fps"] = float(getattr(config, "source_nominal_fps", 0.0) or 0.0)
        # The NDI runtime (cyndilib) is installed from the desktop app the first time NDI is chosen there; the page
        # says so instead of letting a source list stay empty without a reason.
        result["ndi_runtime_available"] = ndi_runtime_available()

    if tab in ("capture", "model"):
        # Read-only extra: the Weapon Detection method (owned by the "inference" tab) decides which
        # weapon-scan / HUD controls these tabs show, exactly like capture_page / model_page do in Qt.
        result["second_inference_mode"] = str(getattr(config, "second_inference_mode", "off"))

    if tab == "inference":
        # Read-only extra: Sticky Target Lock is owned by the "aim" tab but the
        # retention / tracking cards here only apply while it is on (same
        # visibility rule as inference_page.py's _updateTrackingVisibility()).
        result["sticky_lock_enabled"] = bool(getattr(config, "sticky_lock_enabled", False))
        # Read-only extras mirroring inference_page.py's own visibility rules: Follow Mouse is meaningless
        # for the external feeds (uvc/ndi/udp).
        result["screenshot_method"] = str(getattr(config, "screenshot_method", "mss"))
        # Read-only extra: the reduced rate cannot apply while Always Aim / Always Auto-Fire is on.
        from .detect_mode import reduced_rate_ignored
        result["reduced_rate_ignored"] = bool(reduced_rate_ignored(config))
        # The loaded model's class names for the Target Classes list (empty for a single-class or nameless model, which
        # hides the list exactly like the Qt page does). Filled on every model load by the AI loop.
        result["target_class_names"] = class_name_list(getattr(config, "_detect_class_names", None))

    if tab == "aim":
        # Read-only extra: the Anchor Estimator group is shown while Box Prediction (Inference tab) is on
        # (same rule as aim_page._updateAnchorEstimatorVisibility()).
        result["anchor_enabled"] = bool(getattr(config, "anchor_enabled", False))
        # Read-only: which weapon the recoil pattern follows and whether it has a pattern.
        from .recoil_pattern import describe_context
        result["recoil_status"] = describe_context(getattr(config, "recoil_context", None))

    if tab == "keys":
        # Read-only extras — these three drive the Keys & HW panel's own
        # visibility rules (MAKCU-mode groups vs. Aim/Fire Keys groups;
        # Inference card hidden when keep_detecting; Auto Aim Key/Aim Mode/
        # Disengage Delay hidden when always_aim) but each is *owned* by a
        # different tab/route: mouse_move_method by the "aim" tab's own
        # schema entry, keep_detecting by the "inference" tab's, always_aim
        # by the dedicated POST /api/control/always_aim route (its
        # idle_detect_enabled coupling means it must never be a plain
        # generic-schema field — see app_controller.set_always_aim()).
        result["vigem_net_token_set"] = bool(getattr(config, "vigem_net_token", ""))
        result["mouse_move_method"] = getattr(config, "mouse_move_method", "")
        result["keep_detecting"] = bool(getattr(config, "keep_detecting", False))
        result["always_aim"] = bool(getattr(config, "always_aim", False))

    if tab == "visuals":
        # Read-only extras that decide which options are worth showing (same rules as visuals_page.py):
        # the stick gauge belongs to the vigem_network mouse method, the anchor overlay to Anchor Box
        # Prediction, the predicted-aim marker to Prediction / Kalman.
        result["mouse_move_method"] = str(getattr(config, "mouse_move_method", ""))
        result["anchor_enabled"] = bool(getattr(config, "anchor_enabled", False))
        result["prediction_or_kalman"] = bool(
            getattr(config, "prediction_enabled", False) or getattr(config, "kalman_enabled", False))
        # Read-only extras — web_esp_enabled's canonical write is the
        # dedicated action route (see _SCHEMA["visuals"]'s comment above),
        # but the panel still needs to know the live enabled/running state
        # and connect URL to render its Web ESP group correctly.
        result["web_esp_enabled"] = bool(getattr(config, "web_esp_enabled", False))
        try:
            from core import esp_server
            result["web_esp_running"] = esp_server.is_running()
            result["web_esp_url"] = esp_server.connect_url() if result["web_esp_running"] else ""
        except Exception:
            result["web_esp_running"] = False
            result["web_esp_url"] = ""
        result["gpu_monitor_status"] = gpu_monitor_status(config)
        # Visual Debug panel positions (core/debug_layout.py): read-only here, written by set_debug_layout().
        result.update(get_debug_layout(config))

    return result


_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off", ""})


def _parse_bool(value):
    """Strict bool parse for request bodies: real bools, 0/1, and the usual
    true/false words. Returns None for anything else (so "false" is False,
    not True as bool("false") would be)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    return None


def apply_tab_settings(config, tab: str, updates: dict) -> dict:
    """Validate + write a partial {field: display_value} dict.

    Two-pass: every field is validated and coerced before anything is
    written to config, so a bad field anywhere in the body leaves config
    completely untouched instead of partially applied.

    Returns {"ok": False, "reason": ..., "field": ...} on the first
    problem found (unknown_tab / invalid_body / unknown_field /
    invalid_choice / invalid_value), or {"ok": True, "applied": {...}}
    (post-write values, in display units) on success.
    """
    schema = _SCHEMA.get(tab)
    if schema is None:
        return {"ok": False, "reason": "unknown_tab"}
    if not isinstance(updates, dict):
        return {"ok": False, "reason": "invalid_body"}

    to_apply: dict = {}
    for field, value in updates.items():
        spec = schema.get(field)
        if spec is None:
            return {"ok": False, "reason": "unknown_field", "field": field}
        ftype = spec["type"]

        if spec.get("write_only") and not str(value):
            continue                    # an empty write means "leave the stored secret as it is"
        if ftype == "bool":
            parsed = _parse_bool(value)
            if parsed is None:
                return {"ok": False, "reason": "invalid_value", "field": field}
            to_apply[field] = parsed
        elif ftype == "choice":
            # Choices are usually strings (e.g. "mss"), matched case-
            # insensitively — but a few fields (cam_motion_comp_size,
            # makcu_baud_rate) have int-valued choices instead, matched by
            # string comparison then stored back as the matched choice's
            # own type, so an int-valued choice list round-trips as int
            # rather than being coerced into a string.
            text = str(value).strip()
            matched = None
            for choice in spec["choices"]:
                if isinstance(choice, str):
                    if text.lower() == choice.lower():
                        matched = choice
                        break
                elif text == str(choice):
                    matched = choice
                    break
            if matched is None:
                return {"ok": False, "reason": "invalid_choice", "field": field}
            to_apply[field] = matched
        elif ftype == "str":
            to_apply[field] = str(value)
        elif ftype == "int_list":
            cleaned = parse_int_list(value, spec.get("min", 0), spec.get("max", 9999), spec.get("max_len", 64))
            if cleaned is None:
                return {"ok": False, "reason": "invalid_value", "field": field}
            to_apply[field] = cleaned
        else:  # "int" / "float" — bounds are expressed in display units
            try:
                num = float(value)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "invalid_value", "field": field}
            # NaN slips through min/max clamping (max(nan, lo) is nan) and
            # inf breaks int(round()); neither is ever a meaningful setting.
            if not math.isfinite(num):
                return {"ok": False, "reason": "invalid_value", "field": field}
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None:
                num = max(num, lo)
            if hi is not None:
                num = min(num, hi)
            if spec.get("reciprocal"):
                if num <= 0:
                    return {"ok": False, "reason": "invalid_value", "field": field}
                to_apply[field] = 1.0 / num  # stored as-is, never rounded
                continue
            config_value = num / spec.get("scale", 1.0)
            to_apply[field] = int(round(config_value)) if ftype == "int" else config_value

    for field, coerced in to_apply.items():
        if schema[field].get("derived"):
            _DERIVED[schema[field]["derived"]][1](config, coerced)
        else:
            _set_nested(config, schema[field].get("attr", field), coerced)
    _post_apply(config, to_apply)

    return {"ok": True, "applied": get_tab_settings(config, tab)}


def _post_apply(config, written: dict) -> None:
    """Side effects every writer shares (so no client has to remember them) and normalisation of
    retired values an old script may still send (kept accepted for API compatibility)."""
    if "mouse_move_method" in written and "mouse_click_method" not in written:
        from .aim_coupling import click_method_for_move
        config.mouse_click_method = click_method_for_move(
            str(written["mouse_move_method"]), getattr(config, "mouse_click_method", "mouse_event"))
    if "anchor_mode" in written:
        from .config import migrate_anchor_settings
        migrate_anchor_settings(config)
    if written.get("afov_position") == "custom":
        config.afov_position = "center"
    if "switch_interval_ms" in written:
        from . import perf_tuning
        config.switch_interval_ms = perf_tuning.normalize_switch_interval_ms(config.switch_interval_ms)
        perf_tuning.apply_switch_interval(config)
    _apply_cross_field_rules(config, written)


_PID_KP_SAFE_MAX = 0.5


def _apply_cross_field_rules(config, written: dict) -> None:
    """Rules the desktop page enforces between fields, applied for every client of this API (the echo of the write
    shows the result, so a client sees what was adjusted)."""
    # P gain: above 0.50 only with Unsafe Mode on (the desktop slider stops at 0.50 otherwise); leaving Unsafe Mode
    # brings both gains back under the cap, as aim_page._onPidUnsafeChanged() does. The schema alone allowed 1.0.
    if {"pid_unsafe_mode", "pid_kp_x", "pid_kp_y"} & set(written) and not bool(getattr(config, "pid_unsafe_mode", False)):
        for name in ("pid_kp_x", "pid_kp_y"):
            value = getattr(config, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > _PID_KP_SAFE_MAX:
                setattr(config, name, _PID_KP_SAFE_MAX)
    # Game profile: picking a game also sets its HUD region from game.json (model_page._onHudGameChanged()).
    if "hud_game" in written and "hud_roi_coords" not in written:
        config.hud_roi_coords = get_game_profiles()["games"].get(str(written["hud_game"]), "")
    # The FOV radius curve needs a span to widen over: "full expansion" at least 5 points past "shrink start"
    # (validate_config() applied this at the next load, silently changing what the page had shown).
    for prefix in ("fov", "afov"):
        start_name, end_name = f"{prefix}_shrink_start", f"{prefix}_expand_end"
        if start_name in written or end_name in written:
            start, end = getattr(config, start_name, None), getattr(config, end_name, None)
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end < start + 0.05:
                setattr(config, end_name, min(2.0, start + 0.05))


def get_debug_layout(config) -> dict:
    """The Visual Debug panel positions plus the screen size the editor draws its miniature for."""
    from core import debug_layout
    def _px(name, default):
        try:
            v = int(getattr(config, name, default))
        except (TypeError, ValueError, OverflowError):
            return default
        return v if v > 0 else default
    return {
        "debug_panel_positions": debug_layout.encode(getattr(config, "debug_panel_positions", None)),
        "debug_screen_w": _px("width", 1920),
        "debug_screen_h": _px("height", 1080),
    }


def set_debug_layout(config, layout) -> dict:
    """Replace the saved panel positions. ``layout`` is ``{panel: [fx, fy]}``; an empty dict puts every panel back in
    its corner. Anything that is not an object is refused; unknown panels and bad numbers inside it are dropped."""
    from core import debug_layout
    if not isinstance(layout, dict):
        return {"ok": False, "reason": "invalid_layout"}
    config.debug_panel_positions = debug_layout.encode(layout)
    return {"ok": True, "layout": config.debug_panel_positions}


def gpu_monitor_status(config) -> str:
    """One line for the Visuals tab's GPU Monitoring card, mirroring the Qt
    page: whether NVML is installed and what the status panel's monitor found."""
    from core.gpu_monitor import nvml_installed
    if not nvml_installed():
        return "NVML module not found: the bundled pynvml (src/python/dependencies) is missing, so reinstall or update Axiom."
    support = getattr(config, "gpu_sensor_support", None) or {}
    if not getattr(config, "status_panel_show_gpu", False):
        return "NVML installed."
    if support.get("status") == "ok":
        return "Reading " + (support.get("name") or "NVIDIA GPU") + "."
    if support.get("status") == "no_gpu":
        return "NVML is installed, but no NVIDIA GPU or driver was found."
    return "NVML installed. Waiting for the status panel to read the GPU."


# ---------------------------------------------------------------------------
# Model Info — mirrors model_page.py's _ModelInspectWorker
# ---------------------------------------------------------------------------

def get_model_info(config, model_path: str) -> dict:
    """Live-inspect model_path, joining the same "  •  "-separated parts
    string _ModelInspectWorker.run() builds in the GUI.

    Prefers a cached trt_cache/<stem>*.engine over the raw .onnx when
    TensorRT is the active provider, same as _updateModelInfo(). Needs
    onnxruntime (via model_detect.inspect_model) — already a hard
    dependency of the whole app on the host machine, just unusable in a
    sandbox without it.
    """
    from .app_controller import resolve_model_path

    resolved, reason = resolve_model_path(model_path, confine=True)   # the path comes from the request
    if resolved is None:
        return {"ok": False, "reason": reason}

    from .model_runtime import compose_info_text, describe_runtime, resolve_engine_path

    # Inspect the cached TensorRT engine for the precision actually in use (the running one
    # when this model is loaded, else the selection) -- not "last in sort order".
    runtime = describe_runtime(config, resolved)
    inspect_path = resolve_engine_path(config, resolved, runtime) or resolved

    try:
        from model_detect import inspect_model
    except ImportError as exc:
        return {"ok": False, "reason": "model_detect_unavailable", "detail": str(exc)}

    try:
        info = inspect_model(inspect_path)
    except Exception as exc:
        # Mirrors the GUI worker's own broad except — inspection failures
        # (corrupt file, unsupported opset, missing TRT bindings) are
        # displayed as the info text itself, not treated as a request error. (Exception, not BaseException: a
        # Ctrl+C or SystemExit must not be turned into text.)
        logger.warning("[WebControl] inspecting %s failed: %s", inspect_path, exc, exc_info=True)
        return {"ok": True, "text": str(exc)[:120], "runtime": runtime}

    return {"ok": True, "text": compose_info_text(info, runtime), "runtime": runtime}


# ---------------------------------------------------------------------------
# Model Notes — mirrors model_page.py's _load_notes()/_save_notes()/
# _default_template() (same user/model_notes.json, same default text)
# ---------------------------------------------------------------------------

def _notes_path() -> str:
    from core.paths import user_path
    return user_path("model_notes.json")


def _default_template(model_name: str) -> str:
    return (
        f"### Recommend settings for {model_name}\n"
        "**Game Settings**\n"
        "Enter settings here\n\n"
        "**AI Settings**\n"
        "Enter settings here"
    )


def _load_notes() -> dict:
    p = _notes_path()
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def get_model_notes(model_name: str) -> str:
    """Saved markdown notes for model_name, or the same default template
    the GUI's _ModelNotesCard shows when nothing has been saved yet."""
    if not model_name:
        return ""
    text = _load_notes().get(model_name)
    return text if text else _default_template(model_name)


def save_model_notes(model_name: str, text: str) -> bool:
    if not model_name:
        return False
    notes = _load_notes()
    notes[model_name] = text
    with open(_notes_path(), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=2)
    return True


# ---------------------------------------------------------------------------
# Open Model Folder — mirrors model_page.py's _openModelFolder()
# ---------------------------------------------------------------------------

def open_model_folder() -> bool:
    """Open Model/ in the file explorer of the machine running Axiom —
    NOT on the remote web client, same as the GUI button. Returns False if
    Model/ doesn't exist or os.startfile isn't available (non-Windows)."""
    model_dir = os.path.join(project_root, "Model")
    if not os.path.isdir(model_dir):
        return False
    if not hasattr(os, "startfile"):
        return False
    os.startfile(model_dir)
    return True


# ---------------------------------------------------------------------------
# Model HUD Settings — game.json + Model_Hud/ listing
# ---------------------------------------------------------------------------

def get_game_profiles() -> dict:
    """{"games": {name: roi_coords}} from game.json, mirroring
    model_page.py's _loadGameJson()."""
    path = os.path.join(project_root, "game.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"games": {k: v for k, v in data.items() if isinstance(k, str)}}
    except Exception:
        return {"games": {}}


def get_hud_models() -> list[str]:
    """Sorted .onnx basenames under Model_Hud/ — same pattern as
    app_controller.list_models(), different directory.

    Case-insensitive on the extension so ``.ONNX`` files appear on
    case-sensitive filesystems.
    """
    model_dir = os.path.join(project_root, "Model_Hud")
    if not os.path.exists(model_dir):
        return []
    return sorted(
        name for name in os.listdir(model_dir)
        if name.lower().endswith(".onnx")
        and os.path.isfile(os.path.join(model_dir, name))
    )


# ---------------------------------------------------------------------------
# UVC / NDI device probing — mirrors capture_page.py's _UvcProbeWorker and
# _refreshNdiSources(), combined into single-shot responses
# ---------------------------------------------------------------------------

def probe_uvc(device_index: int, method: str, width: int, height: int) -> dict:
    """One-shot device/resolution/FPS enumeration. Mirrors _UvcProbeWorker,
    which makes these same three calls off the Qt GUI thread so device I/O
    doesn't freeze the UI — here they just run in FastAPI's own threadpool
    (a plain `def` route, not `async def`), same effect."""
    try:
        from core.screen_capture import (
            list_supported_uvc_resolutions,
            list_supported_uvc_fps,
            list_uvc_device_names,
        )
    except Exception as exc:
        return {"ok": False, "reason": "screen_capture_unavailable", "detail": str(exc)}

    try:
        resolutions = list_supported_uvc_resolutions(device_index, method)
    except Exception:
        resolutions = []
    try:
        fps_list = list_supported_uvc_fps(device_index, width, height, method)
    except Exception:
        fps_list = []
    try:
        device_names = list_uvc_device_names()
    except Exception:
        device_names = []

    return {
        "ok": True,
        "resolutions": [[w, h] for w, h in resolutions],
        "fps_list": list(fps_list),
        "device_names": list(device_names),
    }


def get_ndi_sources() -> dict:
    """Mirrors _refreshNdiSources()'s discovery half (not the reconnect
    side-effect — the client sets ndi_source_name/ndi_force_reconnect
    itself via apply_tab_settings once it knows which source to pick)."""
    try:
        from core.screen_capture import list_available_ndi_source_details
    except Exception as exc:
        return {"ok": False, "reason": "screen_capture_unavailable", "detail": str(exc)}
    try:
        sources = list_available_ndi_source_details()
    except Exception:
        sources = []
    return {"ok": True, "sources": sources}


def get_local_ips() -> list[str]:
    """Non-loopback IPv4 addresses for this machine. Reimplements
    capture_page.py's module-level _get_local_ips() (pure socket logic, no
    Qt import) rather than importing that GUI file."""
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            if info[0] == socket.AF_INET:
                ip = info[4][0]
                if ip and not ip.startswith("127.") and ip not in ips:
                    ips.append(ip)
    except Exception:
        pass
    if not ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    ips.append(ip)
            finally:
                s.close()
        except Exception:
            pass
    return ips


# ---------------------------------------------------------------------------
# Hotkey rebinding — VK-code options for the Keys & HW panel's select-based
# rebind fields. The Qt GUI's KeyBindButton live-captures a keypress (a
# global win32api.GetAsyncKeyState() poll, so it works even while the app is
# unfocused) — that mechanism can't be safely replicated from a remote
# browser: there's no equivalent of global OS-level key polling from a web
# page, and browser key/mouse-button codes (KeyboardEvent.code,
# MouseEvent.button) don't match this app's own VK-code scheme at all,
# so a naively-translated live-captured browser event could silently bind
# the wrong input. A known-good dropdown sacrifices "press to bind" UX for
# correctness instead.
# ---------------------------------------------------------------------------

def list_vk_options() -> list[dict]:
    """Named VK-code options, sourced from win_utils.vk_codes.VK_CODE_MAP —
    a plain pure-Python table (no Qt/win32api import of its own), reused
    directly rather than copied, unlike keys_page.py's separate/parallel
    VK_CODE_TRANSLATION_MAP (a GUI file). Importing win_utils.vk_codes still
    executes win_utils/__init__.py first (Python always runs a package's
    __init__ on any submodule import), which does pull in win32api — fine on
    the real Windows host this runs on, just unusable in a non-Windows
    sandbox, same as every other win_utils-touching function in this
    codebase.

    A synthetic 0 = "None / Unbound" entry is prepended, matching this
    app's own "0 = unbound" convention (not itself a key in VK_CODE_MAP).
    """
    try:
        from win_utils.vk_codes import VK_CODE_MAP
    except Exception:
        VK_CODE_MAP = {}
    options = [{"code": 0, "label": "None / Unbound"}]
    for code, label in VK_CODE_MAP.items():
        options.append({"code": code, "label": label})
    return options


def get_serial_ports() -> dict:
    """Enumerate COM ports, mirroring keys_page.py's/aim_page.py's own live
    serial-port refresh (serial.tools.list_ports.comports()) — used here
    for the MAKCU COM Port select (Arduino's own COM Port isn't exposed;
    the whole Arduino group is out of scope, see CLAUDE.md)."""
    try:
        import serial.tools.list_ports
    except Exception as exc:
        return {"ok": False, "reason": "serial_unavailable", "detail": str(exc)}
    try:
        ports = [p.device for p in serial.tools.list_ports.comports()]
    except Exception:
        ports = []
    return {"ok": True, "ports": ports}


def reset_humanization(config) -> dict:
    """Replace config.humanization with a fresh HumanizationConfig(),
    mirroring aim_page.py's _onHumanizationResetClicked() exactly — reusing
    the real dataclass's own defaults rather than duplicating them here, so
    this can never drift from core/humanization.py's actual defaults."""
    try:
        from core.humanization import HumanizationConfig
    except Exception as exc:
        return {"ok": False, "reason": "humanization_unavailable", "detail": str(exc)}
    config.humanization = HumanizationConfig()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Web ESP overlay — start/stop lives in app_controller.py (mirrors AI start/
# stop and MAKCU connect/disconnect: a real service lifecycle action, not a
# plain Config write). This module only holds the "open in browser" action,
# same tier as open_model_folder() — reads state, no Config mutation.
# ---------------------------------------------------------------------------

def open_web_esp_in_browser() -> bool:
    """Open the running Web ESP overlay's URL in a browser ON THE HOST
    MACHINE running Axiom — not on the remote client — mirroring
    visuals_page.py's _onWebEspOpen(). Returns False if the server isn't
    running."""
    try:
        from core import esp_server
        if not esp_server.is_running():
            return False
        url = esp_server.connect_url()
    except Exception:
        return False
    if not url:
        return False
    import webbrowser
    webbrowser.open(url)
    return True


# ---------------------------------------------------------------------------
# Config presets — mirrors configs_page.py's preset management, via
# core.config_manager.ConfigManager (a pure-Python core module, no Qt/
# onnxruntime — safe to import directly rather than defer). A fresh
# instance is created per call rather than threading the Qt app's real one
# through web_control_server.start(): ConfigManager holds no state beyond
# a directory path, so a throwaway instance pointed at the same "presets"
# directory behaves identically — every operation is plain file I/O.
#
# configs_page.py's two-_ManagerBox split (see its own module docstring)
# is mirrored here by two factories — _config_manager() (aim-only,
# "presets") and _full_config_manager() (aim_only=False, "configs") — and
# two parallel sets of thin one-line wrappers below: the *_preset ones
# operate on the aim-only manager (unchanged from before), the *_full_config
# ones on the full-snapshot one. Each pair is intentionally still a
# separate named function rather than a shared generic wrapper, matching
# every other thin single-purpose helper in this module.
# ---------------------------------------------------------------------------

def _config_manager():
    from core.config_manager import ConfigManager
    return ConfigManager()


def _full_config_manager():
    from core.config_manager import ConfigManager
    return ConfigManager(aim_only=False)


def list_config_presets() -> list[str]:
    return _config_manager().get_config_list()


def list_full_configs() -> list[str]:
    return _full_config_manager().get_config_list()


def save_config_preset(config, name: str) -> dict:
    """Mirrors configs_page.py's Create/Save buttons (both call
    ConfigManager.save_config() — Create for a new name, Save to overwrite
    the selected one; the GUI's distinction is just which confirmation
    dialog it shows first, not a different underlying call)."""
    ok = _config_manager().save_config(config, name)
    return {"ok": ok}


def save_full_config(config, name: str) -> dict:
    """Full-config counterpart of save_config_preset() — saves every
    setting, not just aim-related ones."""
    ok = _full_config_manager().save_config(config, name)
    return {"ok": ok}


def preview_config_preset(config, name: str) -> dict:
    """Dry-run of load_config_preset() — what would change without
    applying it, mirroring the GUI's pre-load diff confirmation."""
    changes = _config_manager().preview_config_changes(config, name)
    if changes is None:
        return {"ok": False, "reason": "read_failed"}
    return {"ok": True, "changes": changes}


def preview_full_config(config, name: str) -> dict:
    """Full-config counterpart of preview_config_preset()."""
    changes = _full_config_manager().preview_config_changes(config, name)
    if changes is None:
        return {"ok": False, "reason": "read_failed"}
    return {"ok": True, "changes": changes}


def load_config_preset(config, name: str) -> dict:
    ok = _config_manager().load_config(config, name)
    return {"ok": ok}


def load_full_config(config, name: str) -> dict:
    ok = _full_config_manager().load_config(config, name)
    return {"ok": ok}


def delete_config_preset(name: str) -> dict:
    ok = _config_manager().delete_config(name)
    return {"ok": ok}


def delete_full_config(name: str) -> dict:
    ok = _full_config_manager().delete_config(name)
    return {"ok": ok}


def rename_config_preset(old_name: str, new_name: str) -> dict:
    ok = _config_manager().rename_config(old_name, new_name)
    return {"ok": ok}


def rename_full_config(old_name: str, new_name: str) -> dict:
    ok = _full_config_manager().rename_config(old_name, new_name)
    return {"ok": ok}


_PRESET_SLOT_COUNT = 5


def get_preset_slots(config) -> list[str]:
    """The web control client's "Quick Presets" sidebar section — 5
    one-click shortcuts to a saved aim preset, each independently
    assignable. Defensively padded/truncated to exactly _PRESET_SLOT_COUNT
    regardless of what's actually stored on config.preset_slots (a stale
    config.json from a version with a different slot count, or a
    hand-edited file, shouldn't be able to desync the client's fixed
    5-button layout)."""
    slots = list(getattr(config, "preset_slots", None) or [])
    slots = slots[:_PRESET_SLOT_COUNT]
    slots += [""] * (_PRESET_SLOT_COUNT - len(slots))
    return slots


def set_preset_slot(config, index: int, name: str) -> dict:
    """Assigns (or clears, if `name` is empty) which saved preset one of
    the 5 quick-load slots points at. This only records the *assignment* —
    loading a slot is a separate action the client already does via the
    existing POST /api/configs/load with the assigned name, same route the
    Configs tab's own Load button uses.

    A non-empty `name` must match a real saved preset (list_config_presets())
    — refuses outright rather than silently storing a dangling reference
    that would fail confusingly later when the operator actually clicks
    Load. Persists via core.config.save_config() (deferred import, this
    module's usual convention) since preset_slots is Web-Control UI state
    on the real Config, not preset data itself. A save that fails keeps the
    assignment for this session and says so: ``{"ok": True, "persisted": False}``.
    """
    if not isinstance(index, int) or not (0 <= index < _PRESET_SLOT_COUNT):
        return {"ok": False, "reason": "invalid_index"}
    name = name or ""
    if name and name not in list_config_presets():
        return {"ok": False, "reason": "not_found"}

    slots = get_preset_slots(config)
    slots[index] = name
    config.preset_slots = slots

    # The assignment works for this session either way, but one that never reached disk vanishes at the next
    # restart while the page keeps showing it. The failure used to be swallowed and the reply said plain ok, so
    # say it (log + "persisted": false) and let the client warn.
    try:
        from core.config import save_config
        persisted = save_config(config) is not False
    except Exception:
        logger.warning("[WebControl] saving config.json after assigning a preset slot failed", exc_info=True)
        persisted = False
    if not persisted:
        logger.warning("[WebControl] preset slot %d -> %r is active but is not saved to config.json", index, name)
        return {"ok": True, "persisted": False}
    return {"ok": True}


def _open_folder(mgr) -> bool:
    """Opens a ConfigManager's directory in the host machine's file
    explorer — same "opens on the host, not the remote browser" caveat as
    open_model_folder()."""
    if not os.path.isdir(mgr.configs_dir):
        return False
    if not hasattr(os, "startfile"):
        return False
    os.startfile(mgr.configs_dir)
    return True


def open_configs_folder() -> bool:
    return _open_folder(_config_manager())


def open_full_configs_folder() -> bool:
    return _open_folder(_full_config_manager())


def _export_content(mgr, name: str) -> dict:
    """Returns a saved file's raw JSON content for the browser to
    download — the natural web equivalent of the GUI's Export (which opens
    a save-path dialog on the host, meaningless remotely, since the server
    already has the file — the browser downloading it to the client's own
    machine is actually the more useful direction for a remote operator)."""
    if name not in mgr.get_config_list():
        return {"ok": False, "reason": "not_found"}
    path = os.path.join(mgr.configs_dir, f"{name}.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError:
        return {"ok": False, "reason": "read_failed"}
    return {"ok": True, "name": name, "content": content}


def export_config_preset_content(name: str) -> dict:
    return _export_content(_config_manager(), name)


def export_full_config_content(name: str) -> dict:
    return _export_content(_full_config_manager(), name)


def _recognised_setting_count(mgr, data: dict) -> int:
    """How many of the file's values are settings this manager would actually apply."""
    from core.config_manager import _filter_to_aim_preset_fields, _settings_from_file
    flat = _settings_from_file(data)
    if getattr(mgr, "aim_only", False):
        flat = _filter_to_aim_preset_fields(flat)
    from core.config import _FIELD_MAP
    return sum(1 for key in flat if key in _FIELD_MAP or key == "humanization")


def _import_content(mgr, content: str) -> dict:
    """Web equivalent of ConfigManager.import_config(path) — that method
    takes a HOST-side file path, which a browser's file picker can never
    hand to a network request (browsers only ever expose the *content* of
    a locally-picked file, never its path on the picking machine). This
    reimplements the same name-extraction/uniqueness/write logic directly
    against parsed JSON content instead of a path.

    The content must hold at least one setting the manager would apply (an empty object, or any other JSON that is
    not a preset/config, used to import "successfully" as a useless file), and the file is written atomically so
    a failure never leaves a half-written preset in the list.
    """
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"ok": False, "reason": "invalid_json"}
    if not isinstance(data, dict):
        return {"ok": False, "reason": "invalid_json"}
    if _recognised_setting_count(mgr, data) == 0:
        return {"ok": False, "reason": "no_settings",
                "detail": "This file contains no settings Axiom can use (is it a preset or config exported from Axiom?)"}

    from core.config_manager import _sanitize_config_name

    name = _sanitize_config_name(data.get("name", "imported_config")) or "imported_config"

    # Ensure uniqueness — never overwrite an existing file on import, same
    # as ConfigManager.import_config()'s own _1/_2/... suffix loop.
    original_name = name
    counter = 1
    existing = set(mgr.get_config_list())
    while name in existing:
        name = f"{original_name}_{counter}"
        counter += 1

    data["name"] = name
    path = os.path.join(mgr.configs_dir, f"{name}.json")
    try:
        from core.config import _atomic_write_text
        os.makedirs(mgr.configs_dir, exist_ok=True)
        _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
    except OSError:
        return {"ok": False, "reason": "write_failed"}
    return {"ok": True, "name": name}


def import_config_preset_content(content: str) -> dict:
    return _import_content(_config_manager(), content)


def import_full_config_content(content: str) -> dict:
    return _import_content(_full_config_manager(), content)
