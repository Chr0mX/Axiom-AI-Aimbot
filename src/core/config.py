# config.py
"""Configuration management module - Type-safe configuration using type hints"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import logging
import math
import os
import re
import threading
import time
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

from .humanization import HumanizationConfig
from .paths import user_path


def _get_screen_size() -> tuple[int, int]:
    """Get screen resolution"""
    user32 = ctypes.windll.user32
    user32.SetProcessDPIAware()
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


_MISSING = object()

# App state — persisted to state.json, NOT config.json. Besides the one-time
# flags this holds the Web Control token (a password: config.json gets shared,
# state.json shouldn't be), the last loaded preset/config names and the Web
# Control Quick Preset slots — state the app keeps, not settings you tune.
STATE_FIELDS = (
    'disclaimer_agreed', 'first_run_complete', 'ndi_installer_ran_once',
    'web_control_token', 'active_preset_name', 'active_config_name', 'preset_slots',
)

# Where config.json kept the newer state fields before they moved to
# state.json. from_dict() still reads them so the first launch after the move
# keeps the old token/slots; the next save writes them to state.json only.
_LEGACY_STATE_PATHS = {
    'web_control_token':  'web_control.token',
    'preset_slots':       'web_control.preset_slots',
    'active_preset_name': 'ui.active_preset_name',
    'active_config_name': 'ui.active_config_name',
}

_TRUE_STRINGS = frozenset({'1', 'true', 'yes', 'on'})
_FALSE_STRINGS = frozenset({'0', 'false', 'no', 'off'})


def _coerce_bool(val: Any) -> bool:
    """Coerce a persisted value to bool, handling string-typed booleans.

    ``bool(val)`` alone is wrong here: ``bool("false")`` is ``True`` (any
    non-empty string is truthy), so a hand-edited, legacy, or imported
    config.json storing a *string* for a bool field (``"false"``, ``"0"``)
    silently flips the value to its opposite on load. Recognized bool-like
    strings are parsed explicitly first; anything else falls back to normal
    Python truthiness, which is only reached for values that were never a
    stringified bool in the first place (e.g. already a real bool/int).
    """
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return bool(val)

# Single source of truth for the grouped (v2) schema: maps each flat Config
# attribute to its dotted path in the nested JSON. Drives to_dict() and from_dict().
# Fields intentionally absent (never persisted): runtime-derived (current_provider),
# auto-detected (model_input_size), constants (latency_stats_alpha), state (see
# STATE_FIELDS), and the specially-handled crosshair color triplet + humanization
# dataclass.
_FIELD_MAP = {
    # --- model ---
    'model_path':                 'model.path',
    'inference_backend':          'model.backend',
    'dml_cpu_fallback':           'model.dml_cpu_fallback',
    'trt_fp16_enabled':           'model.trt_fp16_enabled',

    # --- capture ---
    'screenshot_method':          'capture.screenshot_method',
    'uvc_device_index':           'capture.uvc.device_index',
    'uvc_width':                  'capture.uvc.width',
    'uvc_height':                 'capture.uvc.height',
    'uvc_fps':                    'capture.uvc.fps',
    'uvc_capture_method':         'capture.uvc.capture_method',
    'uvc_dshow_backend':          'capture.uvc.dshow_backend',
    'uvc_ffmpeg_enabled':         'capture.uvc.ffmpeg_enabled',
    'uvc_video_format':           'capture.uvc.video_format',
    'uvc_ffmpeg_path':            'capture.uvc.ffmpeg_path',
    'uvc_crop_mode':              'capture.uvc.crop_mode',
    'ndi_source_name':            'capture.ndi.source_name',
    'ndi_bandwidth':              'capture.ndi.bandwidth',
    'udp_bind_ip':                'capture.udp.bind_ip',
    'udp_bind_port':              'capture.udp.bind_port',
    'udp_recv_buffer_size':       'capture.udp.recv_buffer_size',
    'udp_frame_timeout':          'capture.udp.frame_timeout',
    'uvc_show_window':            'capture.preview.enabled',
    'uvc_always_on_top':          'capture.preview.always_on_top',
    'preview_crop_to_detection':  'capture.preview.crop_to_detection',
    'preview_fps_cap':            'capture.preview.fps_cap',

    # --- aim ---
    'fov_size':                   'aim.fov_size',
    'fov_height':                 'aim.fov_height',
    'detect_range_size':          'inference.detect_range_size',
    'min_confidence':             'inference.min_confidence',
    'aim_part':                   'aim.aim_part',
    'AimKeys':                    'keys.aim_keys',
    'aim_toggle_key':             'keys.toggle_key',
    'AimToggle':                  'keys.aim_toggle',
    'always_aim':                 'keys.always_aim',
    'aim_start_delay_ms':         'aim.start_delay_ms',
    'keep_detecting':             'inference.keep_detecting',
    'single_target_mode':         'inference.single_target_mode',
    'fov_follow_mouse':           'aim.fov_follow_mouse',
    'fov_circle_filter_enabled':  'aim.fov_circle_filter_enabled',
    'fov_reduce_on_target_enabled': 'aim.fov_reduce.enabled',
    'fov_min_size_pct':           'aim.fov_reduce.min_size_pct',
    'fov_min_size_duration':      'aim.fov_reduce.duration',
    'fov_shrink_mode':            'aim.fov_reduce.mode',
    'fov_expand_delay_ms':        'aim.fov_reduce.expand_delay_ms',
    'fov_recovery_duration_ms':   'aim.fov_reduce.recovery_ms',
    'fov_dynamic_safeguards':     'aim.fov_reduce.dynamic_safeguards',
    'fov_radius_mode':            'aim.fov_reduce.radius.mode',
    'fov_shrink_start':           'aim.fov_reduce.radius.shrink_start',
    'fov_expand_end':             'aim.fov_reduce.radius.expand_end',
    'fov_retention_enabled':      'aim.fov_reduce.retention_enabled',
    'fov_retention_pct':          'aim.fov_reduce.retention_pct',
    'max_move_per_frame_px':      'aim.max_move_per_frame_px',
    'detect_semantic_filter_enabled': 'inference.semantic_filter.enabled',
    'pid_kp_x':                   'aim.pid.x.kp',
    'pid_ki_x':                   'aim.pid.x.ki',
    'pid_kd_x':                   'aim.pid.x.kd',
    'pid_kp_y':                   'aim.pid.y.kp',
    'pid_ki_y':                   'aim.pid.y.ki',
    'pid_kd_y':                   'aim.pid.y.kd',
    'pid_unsafe_mode':            'aim.pid.unsafe_mode',
    'pid_time_normalize':         'aim.pid.time_normalize',
    'aim_y_reduce_enabled':       'aim.y_reduce.enabled',
    'aim_y_reduce_delay':         'aim.y_reduce.delay',
    'aim_y_reduce_floor':         'aim.y_reduce.floor',
    'aim_y_reduce_ramp':          'aim.y_reduce.ramp',
    'aim_y_reduce_settle_px':     'aim.y_reduce.settle_px',
    'aim_y_vel_restore_px_s':     'aim.y_reduce.vel_restore_px_s',
    'kalman_enabled':             'aim.kalman.enabled',
    'kalman_process_noise':       'aim.kalman.process_noise',
    'kalman_measurement_noise':   'aim.kalman.measurement_noise',
    'cam_motion_comp_enabled':    'aim.cam_motion_comp.enabled',
    'head_width_ratio':           'aim.target_area.head_width_ratio',
    'head_height_ratio':          'aim.target_area.head_height_ratio',
    'body_width_ratio':           'aim.target_area.body_width_ratio',
    'aim_adaptive_ratio_enabled': 'aim.target_area.adaptive_ratio.enabled',
    'aim_adaptive_ratio_ref_h':   'aim.target_area.adaptive_ratio.ref_h',
    'aim_posture_aware_enabled':  'aim.target_area.posture_aware.enabled',
    'aim_crouch_aspect_threshold':'aim.target_area.posture_aware.crouch_aspect',
    'aim_custom_y_pct':           'aim.target_area.custom_y_pct',
    'aim_custom_snap_enabled':    'aim.target_area.custom_snap.enabled',
    'aim_custom_snap_glide_ms':   'aim.target_area.custom_snap.glide_ms',
    'aim_custom_snap_inset_px':   'aim.target_area.custom_snap.inset_px',
    'aim_arc_enabled':            'aim.experimental.arc.enabled',
    'aim_arc_max_angle_deg':      'aim.experimental.arc.max_angle_deg',
    'aim_arc_side':               'aim.experimental.arc.side',
    'aim_arc_min_distance_px':    'aim.experimental.arc.min_distance_px',
    'aim_x_offset_frac':          'aim.target_area.x_offset_frac',
    'aim_y_offset_frac':          'aim.target_area.y_offset_frac',
    'aim_ema_smoothing_enabled':  'aim.movement.ema_enabled',
    'aim_ema_smoothing':          'aim.movement.ema',
    'aim_target_class_ids':       'inference.target_class_ids',

    # --- autofire ---
    'auto_fire_key':              'keys.auto_fire',
    'auto_fire_key2':             'keys.auto_fire2',
    'always_auto_fire':           'autofire.always',
    'auto_fire_delay':            'autofire.delay',
    'auto_fire_interval':         'autofire.interval',
    'auto_fire_target_part':      'autofire.target_part',
    'auto_fire_spray':            'autofire.spray',

    # --- tracking ---
    'prediction_enabled':         'tracking.prediction.enabled',
    'prediction_horizon_ms':      'tracking.prediction.horizon_ms',
    'prediction_max_velocity':    'tracking.prediction.max_velocity',
    'prediction_history_len':     'tracking.prediction.history_len',
    'prediction_adaptive_lead':   'tracking.prediction.adaptive_lead',
    'recoil_enabled':             'tracking.recoil.enabled',
    'recoil_strength':            'tracking.recoil.strength',
    'recoil_scale':               'tracking.recoil.scale',
    'recoil_without_target':      'tracking.recoil.without_target',
    'recoil_on_target':           'tracking.recoil.on_target',
    'prediction_accel_comp':      'tracking.prediction.accel_comp',
    'prediction_capture_timestamps': 'tracking.prediction.capture_timestamps',
    'prediction_lsq_fit':         'tracking.prediction.lsq_fit',
    'prediction_velocity_deadzone_px_s': 'tracking.prediction.velocity_deadzone_px_s',
    'afov_source':                'aim.fov_anchor.source',
    'afov_position':              'aim.fov_anchor.position',
    'afov_offset_x':              'aim.fov_anchor.offset_x',
    'afov_offset_y':              'aim.fov_anchor.offset_y',
    'afov_follow_speed':          'aim.fov_anchor.follow_speed',
    'afov_smart_tracking':        'aim.fov_anchor.smart_tracking',
    'afov_lost_behavior':         'aim.fov_anchor.lost.behavior',
    'afov_search_radius_pct':     'aim.fov_anchor.lost.search_radius_pct',
    'afov_radius_mode':           'aim.fov_anchor.radius.mode',
    'afov_shrink_start':          'aim.fov_anchor.radius.shrink_start',
    'afov_expand_end':            'aim.fov_anchor.radius.expand_end',
    'anchor_enabled':             'tracking.anchor.enabled',
    'anchor_mode':                'tracking.anchor.mode',
    'anchor_horizon_ms':          'tracking.anchor.horizon_ms',
    'anchor_strength':            'tracking.anchor.strength',
    'anchor_velocity_smoothing':  'tracking.anchor.velocity_smoothing',
    'anchor_accel_comp':          'tracking.anchor.accel_comp',
    'anchor_confidence_threshold': 'tracking.anchor.confidence_threshold',
    'anchor_history_len':         'tracking.anchor.history_len',
    'anchor_max_distance_pct':    'tracking.anchor.max_distance_pct',
    'anchor_fov_influence_adaptive': 'tracking.anchor.fov_influence_adaptive',
    'anchor_fov_influence_dynamic': 'tracking.anchor.fov_influence_dynamic',
    'sticky_lock_enabled':        'tracking.sticky_lock.enabled',
    'lock_persistence_ms':        'tracking.sticky_lock.persistence_ms',
    'lost_target_timeout_ms':     'tracking.sticky_lock.lost_timeout_ms',
    'min_lock_duration_ms':       'tracking.sticky_lock.min_lock_ms',
    'target_switch_threshold':    'tracking.sticky_lock.switch_threshold',
    'reacquire_radius_px':        'tracking.sticky_lock.reacquire_radius_px',
    'tracking_confidence':        'tracking.sticky_lock.tracking_confidence',
    'target_priority_mode':       'tracking.target_priority.mode',
    'target_priority_confidence_weight': 'tracking.target_priority.confidence_weight',
    'proximity_enabled':          'tracking.proximity.enabled',
    'proximity_strength':         'tracking.proximity.strength',
    'proximity_compete_pct':      'tracking.proximity.compete_pct',
    'proximity_dwell_ms':         'tracking.proximity.dwell_ms',

    # --- performance ---
    'thread_priority':            'performance.thread_priority',
    'switch_interval_ms':         'performance.switch_interval_ms',
    'gpu_preprocess_enabled':     'performance.gpu_preprocess',
    'max_queue_size':             'performance.max_queue_size',
    'detect_interval':            'performance.timing.detect_interval',
    'screenshot_interval':        'performance.timing.capture_interval',
    'idle_detect_enabled':        'performance.timing.idle_enabled',
    'enable_latency_stats':       'performance.latency_stats.enabled',
    'latency_stats_interval':     'performance.latency_stats.interval',

    # --- display ---
    'show_fov':                   'display.show_fov',
    'show_boxes':                 'display.show_boxes',
    'box_full_rect':              'display.box_full_rect',
    'box_line_thickness':         'display.box_line_thickness',
    'fov_line_thickness':         'display.fov_line_thickness',
    'detect_range_line_thickness': 'display.detect_range_line_thickness',
    'tracer_line_thickness':      'display.tracer_line_thickness',
    'aim_marker_line_thickness':  'display.aim_marker_line_thickness',
    'box_corner_length_pct':      'display.box_corner_length_pct',
    'show_detect_range':          'display.show_detect_range',
    'show_confidence':            'display.show_confidence',
    'show_tracer_line':           'display.show_tracer_line',
    'tracer_from_bottom':         'display.tracer_from_bottom',
    'show_aim_prediction_marker': 'display.show_aim_prediction_marker',
    'show_anchor_debug':          'display.show_anchor_debug',
    'show_target_link':           'display.show_target_link',
    'debug_visuals_enabled':      'display.debug.enabled',
    'debug_guides':               'display.debug.guides',
    'debug_readout':              'display.debug.readout',
    'debug_raw_vs_final':         'display.debug.raw_vs_final',
    'debug_labels':               'display.debug.labels',
    'debug_timing':               'display.debug.timing',
    'debug_legend':               'display.debug.legend',
    'debug_opacity':              'display.debug.opacity',
    'debug_panel_positions':      'display.debug.panel_positions',
    'show_stick_gauge':           'display.show_stick_gauge',
    'box_color_theme':            'display.box_color_theme',
    'chroma_box_speed':           'display.chroma_box_speed',
    'show_status_panel':          'display.status_panel.show',
    'status_panel_show_auto_aim': 'display.status_panel.show_aim_status',
    'status_panel_show_aim_toggle': 'display.status_panel.show_aim_toggle',
    'status_panel_show_preset_config': 'display.status_panel.show_preset_config',
    'status_panel_show_model':    'display.status_panel.show_model',
    'status_panel_show_mouse_move': 'display.status_panel.show_mouse_move',
    'status_panel_show_mouse_click': 'display.status_panel.show_mouse_click',
    'status_panel_show_screenshot_method': 'display.status_panel.show_screenshot_method',
    'status_panel_show_screenshot_fps': 'display.status_panel.show_screenshot_fps',
    'status_panel_show_detection_fps': 'display.status_panel.show_detection_fps',
    'status_panel_show_gpu':      'display.status_panel.gpu.enabled',
    'status_panel_gpu_temp': 'display.status_panel.gpu.temp',
    'status_panel_gpu_hotspot': 'display.status_panel.gpu.hotspot',
    'status_panel_gpu_util': 'display.status_panel.gpu.util',
    'status_panel_gpu_vram': 'display.status_panel.gpu.vram',
    'status_panel_gpu_fan': 'display.status_panel.gpu.fan',
    'status_panel_gpu_core_clock': 'display.status_panel.gpu.core_clock',
    'status_panel_gpu_mem_clock': 'display.status_panel.gpu.mem_clock',
    'status_panel_gpu_power': 'display.status_panel.gpu.power',
    'status_panel_gpu_voltage': 'display.status_panel.gpu.voltage',
    'status_panel_gpu_interval_ms': 'display.status_panel.gpu.interval_ms',
    'show_crosshair':             'display.crosshair.show',
    'crosshair_style':            'display.crosshair.style',
    'crosshair_size':             'display.crosshair.size',
    'web_esp_enabled':            'web_esp.enabled',
    'web_esp_http_port':          'web_esp.http_port',
    'web_esp_ws_port':            'web_esp.ws_port',
    'web_esp_fps':                'web_esp.fps',
    'web_control_enabled':        'web_control.enabled',
    'web_control_port':           'web_control.port',

    # --- hardware ---
    'mouse_move_method':          'hardware.mouse_move_method',
    'mouse_click_method':         'hardware.mouse_click_method',
    'arduino_com_port':           'hardware.arduino.port',
    'arduino_baud_rate':          'hardware.arduino.baud_rate',
    'makcu_com_port':             'hardware.makcu.port',
    'makcu_baud_rate':            'hardware.makcu.baud_rate',
    'makcu_aim_button':           'hardware.makcu.aim_button',
    'makcu_aim_mode':             'hardware.makcu.aim_mode',
    'makcu_disengage_delay':      'hardware.makcu.disengage_delay',
    'makcu_always_aim_button':    'hardware.makcu.always_aim_button',
    'makcu_always_aim_mode':      'hardware.makcu.always_aim_mode',
    'makcu_connection':           'hardware.makcu.connection',
    'makcu_udp_host':             'hardware.makcu.udp_host',
    'makcu_udp_port':             'hardware.makcu.udp_port',
    'makcu_device_hotkeys':       'hardware.makcu.device_hotkeys',
    'makcu_lock_physical_move':   'hardware.makcu.lock_physical_move',
    'makcu_mouse_spread_enabled': 'hardware.makcu.mouse_spread.enabled',
    'makcu_mouse_spread':         'hardware.makcu.mouse_spread.percent',
    'xbox_sensitivity':           'hardware.xbox.sensitivity',
    'xbox_deadzone':              'hardware.xbox.deadzone',

    # --- vigem network ---
    'vigem_net_host':             'hardware.vigem_network.host',
    'vigem_net_port':             'hardware.vigem_network.port',
    'vigem_net_token':            'hardware.vigem_network.token',
    'vigem_net_sensitivity':      'hardware.vigem_network.sensitivity',
    'vigem_net_input_deadzone':   'hardware.vigem_network.input_deadzone',
    'vigem_net_game_deadzone':    'hardware.vigem_network.game_deadzone',
    'vigem_net_release_ms':       'hardware.vigem_network.release_ms',
    'remote_btn_enabled':         'hardware.remote_buttons.enabled',
    'remote_aim_button':          'hardware.remote_buttons.aim_button',

    # --- ui ---
    'dark_mode':                  'ui.dark_mode',
    'enable_acrylic':             'ui.enable_acrylic',
    'acrylic_window_alpha':       'ui.acrylic_window_alpha',
    'acrylic_element_alpha':      'ui.acrylic_element_alpha',
    'show_console':               'ui.show_console',
    'show_advanced_settings':     'ui.show_advanced_settings',
    'accent_color':               'ui.accent_color',
    'ui_animations':              'ui.animations',
    'nav_dock':                   'ui.nav_dock',
    'ui_style':                   'ui.style',

    # --- ocr / 2nd inference ---
    'second_inference_mode':      'weapon_detection.mode',
    'second_inference_fps':       'weapon_detection.fps',
    'hud_model_path':             'weapon_detection.hud_model_path',
    'hud_confidence':             'weapon_detection.hud_confidence',
    'hud_game':                   'weapon_detection.hud_game',
    'hud_roi_coords':             'weapon_detection.hud_roi_coords',
    'hud_udp_enabled':            'weapon_detection.hud_udp_enabled',
    'hud_udp_bind_ip':            'weapon_detection.hud_udp_bind_ip',
    'hud_udp_bind_port':          'weapon_detection.hud_udp_bind_port',
    'ocr_udp_enabled':            'weapon_detection.ocr_udp_enabled',
    'ocr_udp_bind_ip':            'weapon_detection.ocr_udp_bind_ip',
    'ocr_udp_bind_port':          'weapon_detection.ocr_udp_bind_port',
    'ocr_roi_coords':             'weapon_detection.ocr_roi_coords',
    # Data collection (core/data_collection.py). The Enable switch is runtime only on purpose: never persisted.
    'mouse_profile_active':           'mouse_profile.active',
    'mouse_profile_theme':            'mouse_profile.theme',
    'mouse_profile_duration_s':       'mouse_profile.duration_s',
    'mouse_profile_cursor_scale':     'mouse_profile.cursor_scale',
    'mouse_profile_target':           'mouse_profile.target',
    'mouse_profile_input':            'mouse_profile.input',
    'data_collection_name':           'data_collection.name',
    'data_collection_interval_ms':    'data_collection.interval_ms',
    'data_collection_start_delay_s':  'data_collection.start_delay_s',
    'data_collection_skip_unchanged': 'data_collection.skip_unchanged',
    'data_collection_change_pct':     'data_collection.change_pct',
    'data_collection_min_confidence': 'data_collection.min_confidence',
    'data_collection_only_while_aiming': 'data_collection.only_while_aiming',
    'data_collection_format':         'data_collection.format',
    'data_collection_jpg_quality':    'data_collection.jpg_quality',
    'data_collection_max_images':     'data_collection.max_images',
    'data_collection_min_free_gb':    'data_collection.min_free_gb',
}


# v2 paths of fields that moved in config_version 3 (keys/inference groups
# split out of aim, MAKCU/Arduino merged, ocr -> weapon_detection). from_dict()
# still reads these, so v2 config.json files and grouped presets load unchanged.
_V2_PATHS = {
    'tracking_confidence': 'inference.tracking_confidence',   # was filed under inference.* (kept out of presets)
    'AimKeys': 'aim.aim_keys',
    'aim_toggle_key': 'aim.aim_toggle_key',
    'AimToggle': 'aim.aim_toggle',
    'always_aim': 'aim.always_aim',
    'auto_fire_key': 'autofire.key',
    'auto_fire_key2': 'autofire.key2',
    'min_confidence': 'aim.min_confidence',
    'detect_range_size': 'aim.detect_range_size',
    'keep_detecting': 'aim.keep_detecting',
    'single_target_mode': 'aim.single_target_mode',
    'aim_target_class_ids': 'aim.target_class_ids',
    'detect_semantic_filter_enabled': 'aim.detect_semantic_filter_enabled',
    'makcu_com_port': 'hardware.devices.makcu.port',
    'makcu_baud_rate': 'hardware.devices.makcu.baud_rate',
    'makcu_connection': 'hardware.devices.makcu.connection',
    'makcu_udp_host': 'hardware.devices.makcu.udp_host',
    'makcu_udp_port': 'hardware.devices.makcu.udp_port',
    'arduino_com_port': 'hardware.devices.arduino.port',
    'arduino_baud_rate': 'hardware.devices.arduino.baud_rate',
    'status_panel_show_auto_aim': 'display.status_panel.show_auto_aim',
    'second_inference_mode': 'ocr.mode',
    'second_inference_fps': 'ocr.fps',
    'hud_model_path': 'ocr.hud_model_path',
    'hud_confidence': 'ocr.hud_confidence',
    'hud_game': 'ocr.hud_game',
    'hud_roi_coords': 'ocr.hud_roi_coords',
    'hud_udp_enabled': 'ocr.hud_udp_enabled',
    'hud_udp_bind_ip': 'ocr.hud_udp_bind_ip',
    'hud_udp_bind_port': 'ocr.hud_udp_bind_port',
}

def _set_path(d: Dict[str, Any], path: str, value: Any) -> None:
    """Set a nested dict value from a dotted path, creating intermediate dicts."""
    keys = path.split('.')
    node = d
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def _get_path(d: Dict[str, Any], path: str) -> Any:
    """Read a nested dict value from a dotted path; returns _MISSING if absent."""
    node = d
    for k in path.split('.'):
        if not isinstance(node, dict) or k not in node:
            return _MISSING
        node = node[k]
    return node


class Config:
    """Main configuration class - All configuration items for Axiom
    
    Contains all configurable parameters, including:
    - Screen and detection area settings
    - Model and inference parameters
    - PID controller parameters
    - Aim and autofire settings
    - Display and performance options
    - Audio hint system
    
    All attributes have type hints to ensure type safety.
    Configuration can be converted between objects and JSON files via to_dict/from_dict methods.
    """
    
    def __init__(self) -> None:
        self.config_version: int = 3

        # Automatically get screen resolution
        self.width, self.height = _get_screen_size()

        self.screenshot_method: str = "dxcam"  # 螢幕截圖方式
        self.uvc_device_index: int = 0
        self.uvc_width: int = self.width
        self.uvc_height: int = self.height
        self.uvc_fps: int = 60
        self.uvc_capture_method: str = "msmf"
        # DirectShow implementation to use when uvc_capture_method == 'dshow':
        #   'v1' = cv2.VideoCapture(CAP_DSHOW) — OpenCV's generic DirectShow
        #     wrapper. No control over the driver's internal buffer/allocator
        #     depth, which is why capture through this path can lag behind
        #     a purpose-built app like OBS on the same device/settings.
        #   'v2' = the native DirectShow-Capture-DLL — owns the filter graph
        #     and allocator directly (see the DirectShow Capture DLL roadmap),
        #     closing that gap. Supports MJPEG and NV12 (uvc_video_format,
        #     restricted to those two in the GUI while v2 is active — see
        #     _resolve_native_dll_pixel_format in screen_capture.py).
        #     Irrelevant/ignored for 'msmf' or 'any'.
        self.uvc_dshow_backend: str = "v1"
        # FFmpeg subprocess capture, only meaningful for capture_method ==
        # 'dshow' + dshow_backend == 'v1' — ffmpeg has no MSMF demuxer on
        # Windows (its capture input is DirectShow only), and v2 already
        # owns the DirectShow graph directly, so routing v2 through an
        # ffmpeg subprocess would defeat the point of using it. Silently
        # ignored outside that one combination.
        self.uvc_ffmpeg_enabled: bool = False
        # Requested pixel/codec format: 'mjpeg' (compressed, highest FPS
        # headroom over USB), 'yuy2' or 'nv12' (raw, uncompressed).
        self.uvc_video_format: str = "mjpeg"
        # uvc_crop_mode applies to every uvc_capture_method:
        #   'dynamic' = the full negotiated frame is captured, Axiom crops
        #     per-frame to the live Detection Range (supports live Detection
        #     Range changes without restarting capture).
        #   'fixed' = the crop rectangle is computed once, centered, at
        #     capture-start (only makes sense centered — matches
        #     FOV-follow-mouse already being forced off for UVC) and reused
        #     every frame; a live Detection Range change needs a capture
        #     restart to take effect. With uvc_ffmpeg_enabled on, the crop
        #     itself also happens inside the ffmpeg subprocess before the
        #     frame is piped back — far less data crosses the subprocess
        #     pipe. Otherwise (in-process cv2/native-DLL capture, no pipe), this only freezes
        #     which region grab() slices — no measurable throughput/CPU
        #     difference from 'dynamic', since the crop already happens
        #     in-process either way.
        # uvc_ffmpeg_path: explicit path to ffmpeg.exe (ffmpeg method only).
        #   Empty = auto-detect (bundled location, then system PATH).
        self.uvc_ffmpeg_path: str = ""
        self.uvc_crop_mode: str = "dynamic"
        self.uvc_show_window: bool = True
        self.uvc_always_on_top: bool = True
        self.preview_crop_to_detection: bool = False
        self.preview_fps_cap: int = 60
        self.ndi_source_name: str = ""
        self.ndi_bandwidth: str = "highest"
        self.ndi_force_reconnect: bool = False
        self.ndi_width: int = self.width
        self.ndi_height: int = self.height
        self.udp_bind_ip: str = "0.0.0.0"
        self.udp_bind_port: int = 5600
        self.udp_recv_buffer_size: int = 65536
        self.udp_frame_timeout: float = 1.0
        self.udp_force_restart: bool = False
        # Actual live stream resolution, updated continuously by
        # UdpCapture._reader_worker from the real decoded frame size — not a
        # user-configured value, since the sender can crop/resize at any
        # time. 0 = not yet probed (no frame received); get_capture_dimensions()
        # falls back to config.width/height in that case.
        self.udp_width: int = 0
        self.udp_height: int = 0
        # Actual negotiated resolution/FPS of the live UVC device, published
        # by UVCCapture.__init__ from its own already-open handle. Lets the
        # GUI show hardware info (capture_page.py's "Query Device") without
        # opening a second competing cv2.VideoCapture to the same device
        # index — most UVC/webcam drivers don't handle two simultaneous open
        # handles gracefully, and a second handle opened while the first is
        # actively streaming (feeding the AI loop) can stall/corrupt frames
        # on the live handle. 0 = UVC not yet initialized as the live backend.
        self.uvc_actual_width: int = 0
        self.uvc_actual_height: int = 0
        self.uvc_actual_fps: float = 0.0
        self.crosshairX: int = self.width // 2
        self.crosshairY: int = self.height // 2

        # Program execution state
        self.Running: bool = True
        self.AimToggle: bool = True
        
        # ONNX model related settings
        self.model_input_size: int = 640
        self.model_path: str = os.path.join('Model', 'ApexLegendsOrbeet_15k.onnx')
        self.current_provider: str = "DmlExecutionProvider"
        self.inference_backend: str = "auto"
        self.thread_priority: str = "high"   # "normal", "above_normal", "high", "time_critical"
        # Python's GIL hand-over interval in ms (core/perf_tuning.py): 0 = interpreter default (5 ms), else 2 / 1 / 0.5.
        # Applied live and at start-up; AXIOM_SWITCH_INTERVAL_MS overrides it.
        self.switch_interval_ms: float = 0
        # Normalise + upload frames on the GPU with a tiny preprocessing model (core/gpu_preprocess.py); CUDA/TensorRT only.
        self.gpu_preprocess_enabled: bool = False
        self.ndi_installer_ran_once: bool = False
        # Hybrid computing: Automatically fallback to CPU when operators are not supported by DirectML
        # ONNX Runtime providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
        self.dml_cpu_fallback: bool = True

        # Aiming and display settings
        self.AimKeys: List[int] = [0x01, 0x06, 0x02]  # Left Click + X2 Key + Right Click
        self.fov_size: int = 200    # FOV width (px). Kept as the pre-existing name/meaning.
        self.fov_height: int = 200  # FOV height (px). Equal to fov_size by default -> a square,
                                     # exactly matching pre-rectangle-support behavior. Independent
                                     # from fov_size lets the FOV become a rectangle (or, with
                                     # fov_circle_filter_enabled, an ellipse) instead of forcing a
                                     # square/circle — see ai_loop_utils.filter_boxes_by_fov().

        # Reduce FOV size while actively tracking a locked target, so a
        # random target entering the edge of the (normally larger) FOV can't
        # steal the lock mid-engagement. Once a target is acquired, both
        # fov_size and fov_height gradually ramp down (same percentage on
        # each axis, so a rectangular/elliptical FOV keeps its aspect ratio
        # while shrinking) from their full configured values to
        # fov_min_size_pct% over fov_min_size_duration seconds, then hold at
        # that minimum for the rest of the engagement — it only widens back
        # out to full size once the lock is lost (current target moved on or
        # died) and a new one is acquired. See filter_boxes_by_fov()'s caller
        # in ai_loop.py and compute_effective_fov()'s docstring for the ramp
        # itself.
        self.fov_reduce_on_target_enabled: bool = False
        self.fov_min_size_pct: float = 50.0     # % of fov_size/fov_height the ramp shrinks down to
        self.fov_min_size_duration: float = 1.0  # seconds the ramp takes to reach fov_min_size_pct (0 = instant)
        # Shrink strategy: 'fixed' (always fov_min_size_pct while locked),
        # 'adaptive' (distance-from-centre + confidence + stability) or
        # 'dynamic' (target velocity/direction changes + detection consistency).
        # A config.json saved before modes existed with the feature on is
        # migrated to 'fixed' in from_dict() so its feel doesn't change.
        self.fov_shrink_mode: str = 'adaptive'
        self.fov_expand_delay_ms: int = 200      # after the lock is released, wait this long before the FOV starts recovering
        self.fov_recovery_duration_ms: int = 400  # time for the FOV to grow from its minimum back to full size
        # Dynamic mode only: (1) cap tightness by boundary proximity like Adaptive does,
        # (2) don't trust speed/direction until the lock has settled. Off = original feel.
        self.fov_dynamic_safeguards: bool = False
        # FOV: Radius (Adaptive and Dynamic). 'fixed' = the mode's own signals set the radius (the original
        # behaviour); 'distance' = the radius follows the target's distance from the crosshair, like Anchor's
        # Distance Adaptive: Min Size up to the start distance, then widening to the full size at the end distance.
        self.fov_radius_mode: str = 'fixed'
        self.fov_shrink_start: float = 0.10      # normalised distance up to which the FOV stays at its minimum
        self.fov_expand_end: float = 0.80        # normalised distance at which the FOV is back at full size
        # Lock retention: a locked target that falls outside the shrunk FOV keeps its identity
        # (tracked, not aimed at) while inside the retention FOV = configured FOV * pct. Needs
        # Sticky Target Lock + Reduce FOV. Off = the lock is dropped as soon as the FOV excludes it.
        self.fov_retention_enabled: bool = False
        self.fov_retention_pct: float = 100.0

        # Anchor FOV (fov_shrink_mode == 'anchor', core/anchor_fov.py): the FOV centre
        # follows an anchor and its radius is controlled independently of it.
        self.afov_source: str = 'detection'      # 'detection' / 'tracker' / 'manual'
        self.afov_position: str = 'center'       # 'center' / 'top' / 'bottom'
        self.afov_offset_x: int = 0              # px added to the anchor point (manual source: from the crosshair)
        self.afov_offset_y: int = 0
        self.afov_follow_speed: float = 12.0     # 1/s approach rate (higher = tighter)
        self.afov_smart_tracking: bool = False   # Smart Centre Tracking (core/fov_centre.py): bounded tracker lead + one adaptive follow stage
        self.afov_lost_behavior: str = 'hold'    # 'hold' / 'return' / 'search'
        self.afov_search_radius_pct: int = 150   # Search: how far the FOV grows, as a % of its own size
        self.afov_radius_mode: str = 'distance'  # 'distance' (crosshair-distance adaptive) / 'fixed'
        self.afov_shrink_start: float = 0.10     # normalised distance where the radius starts to widen
        self.afov_expand_end: float = 0.80       # normalised distance of full size
        # Runtime-only (unpersisted): the Anchor FOV controller's real state, published
        # every frame while the mode is active so every overlay draws what the filter used.
        self.fov_center_x = None                 # None = FOV centred on the crosshair
        self.fov_center_y = None
        self.afov_active: bool = False
        self.afov_has_anchor: bool = False
        self.afov_lost: bool = False
        self.afov_phase: int = 0
        self.afov_anchor_x: float = 0.0
        self.afov_anchor_y: float = 0.0

        # Runtime state — not serialized (see _FIELD_MAP: neither key appears
        # there). The FOV width/height actually in effect THIS frame
        # (fov_size/fov_height, or the shrunk values while the reduce-on-
        # target window is active) — written every frame by ai_loop.py so
        # the in-game overlay, the UVC/NDI/UDP preview's baked-in overlay,
        # and the Web ESP overlay can all draw/reason about the FOV that's
        # actually being used right now, not just the static configured
        # size. Default to fov_size/fov_height themselves so anything
        # reading these before the AI loop's first frame still gets a sane
        # value.
        self.fov_effective_size: float = float(self.fov_size)
        self.fov_effective_height: float = float(self.fov_height)
        # True on frames where the lock is kept outside the control FOV (retention): tracked, not aimed.
        self.lock_track_only: bool = False
        # Bumped once per inference result (ai_loop); the Web ESP broadcaster sends on change.
        self.detection_seq: int = 0

        # Runtime-only (unpersisted, same pattern as fov_effective_size):
        # what the inference loop's live session is ACTUALLY running, as
        # opposed to model_path/trt_fp16_enabled, which are the user's
        # selection and may be ahead of it while a TensorRT build is pending.
        # core/model_selection.py rolls the selection back to these when a
        # conversion fails. model_load_error is the last hot-swap load
        # failure ("" once a swap succeeds) so the GUI/Web UI can show it.
        self.loaded_model_path: str = ""
        self.loaded_model_fp16: bool = False
        self.model_load_error: str = ""
        # Why the AI loop is not running ("" = it is, or nothing to say): drawn as a banner on the UVC/NDI/UDP preview,
        # shown by /api/status. Runtime only.
        self.ai_idle_reason: str = ""

        # AI detection range (square edge length): Separated from fov_size, but must not be smaller than fov_size, and must not be larger than screen height
        self.detect_range_size: int = 320 # AI 偵測範圍（正方形邊長），獨立於 fov_size，但不得小於 fov_size，且不得大於螢幕高度，預設為螢幕高度（與舊版行為相同）
        self.show_confidence: bool = True # 是否在框上顯示置信度
        self.min_confidence: float = 0.80  # 最小置信度，範圍 0~1
        self.aim_part: str = "head"
        
        # Single target mode
        self.single_target_mode: bool = True  # auto-fire/preview see only the target aim picked (aiming itself is unchanged)
        
        # Disclaimer agreement status
        self.disclaimer_agreed: bool = False 

        # 首次啟動設置精靈
        self.first_run_complete: bool = False 
        
        # 頭部和身體區域占比設定
        self.head_width_ratio: float = 0.38    # 頭部寬度占檢測框寬度的比例
        self.head_height_ratio: float = 0.26   # 頭部高度占檢測框高度的比例
        self.body_width_ratio: float = 0.87    # 身體寬度占檢測框寬度的比例

        # Distance-adaptive head ratio — scales head_height_ratio inversely with box height
        # so the aim point stays on the head at all engagement ranges.
        self.aim_adaptive_ratio_enabled: bool = False
        self.aim_adaptive_ratio_ref_h: float = 80.0  # box height (px) where ratio is nominal

        # Posture-aware targeting — detects crouch/slide/prone via box aspect ratio and
        # falls back to center-mass so the aim doesn't overshoot into empty space.
        self.aim_posture_aware_enabled: bool = False
        self.aim_crouch_aspect_threshold: float = 1.2  # box_w/box_h above which = crouching
        self.aim_custom_y_pct: float = 30.0  # Custom aim Y as % of box height (0=top, 100=bottom)
        # Custom "Snap First" (core/aim_snap.py): aim at the nearest part of the box until the crosshair is inside it,
        # then glide to the Custom point. Off = unchanged behaviour.
        self.aim_custom_snap_enabled: bool = False
        self.aim_custom_snap_glide_ms: int = 150
        self.aim_custom_snap_inset_px: int = 0
        # Experimental Lateral Arc (core/aim_arc.py): turn the PID step by a small angle that peaks mid-approach. Off = unchanged.
        self.aim_arc_enabled: bool = False
        self.aim_arc_max_angle_deg: float = 15.0
        self.aim_arc_side: str = "random"          # random | left | right | alternate
        self.aim_arc_min_distance_px: int = 40
        # Additive aim-point nudge as a fraction of the box. 0 leaves the
        # point where the head/body/custom formula put it. X: negative = left.
        # Y: positive = lower in the box.
        self.aim_x_offset_frac: float = 0.0
        self.aim_y_offset_frac: float = 0.0
        # pid keeps the PID. Other values replace the PID step with a fraction
        # of the remaining error (linear, exponential, bezier, adaptive, perlin).
        self.aim_ema_smoothing_enabled: bool = False
        self.aim_ema_smoothing: float = 0.5      # 1 = follow the new step, 0 = hold the previous

        # Target class multi-select — which of the currently loaded model's
        # own class IDs are valid aim targets (e.g. keep class 0 "enemy" but
        # never class 1 "teammate" on a multi-class model). An empty list
        # (the default) means no restriction: every class is a valid target,
        # so a single-class model needs no config at all and existing users
        # see no behavior change. The GUI populates its multi-select from the
        # currently loaded model's own class names — see
        # detection_semantics.sync_detection_class_names_from_backend(),
        # which fills the runtime-only config._detect_class_names dict this
        # list's IDs are meant to index into. Applied unconditionally in
        # filter_detections_by_target_class() — independent of, and always
        # on regardless of, detect_semantic_filter_enabled below, since
        # "which classes count as a target at all" is a deliberate user
        # choice, not a false-positive heuristic.
        self.aim_target_class_ids: List[int] = []
        
        # PID 控制器參數 (分離 X 和 Y 軸)
        self.pid_kp_x: float = 0.26      # 水平 P: 比例 - 主要影響反應速度
        self.pid_ki_x: float = 0.0       # 水平 I: 積分 - 修正靜態誤差
        self.pid_kd_x: float = 0.12      # 水平 D: 微分 - 抑制抖動與過衝
        self.pid_kp_y: float = 0.26      # 垂直 P: 比例
        self.pid_ki_y: float = 0.0       # 垂直 I: 積分
        self.pid_kd_y: float = 0.08      # 垂直 D: 微分
        # GUI-only convenience flag: nothing downstream clamps Kp, the P
        # sliders just cap their travel at 0.50 (the proven-stable band) by
        # default. Enabling this lets the same slider travel span 0.0-1.0
        # instead. Persisted so the unlocked range survives a restart.
        self.pid_unsafe_mode: bool = False
        # Opt-in (off keeps the original per-frame feel): scale the PID's P and I
        # terms by elapsed time so the correction per second is the same at any
        # inference FPS. Identical to off at 60 updates/s.
        self.pid_time_normalize: bool = False

        # Y軸壓槍速度逐漸歸零
        self.aim_y_reduce_enabled: bool = False   # 是否啟用 Y 軸歸零功能
        self.aim_y_reduce_delay: float = 0.6      # 按下瞄準鍵後多久開始歸零 (秒)
        self.aim_y_reduce_floor: float = 0.0      # Minimum Y multiplier after ramp (0.0=full cut, 1.0=no suppression)
        self.aim_y_reduce_ramp: float = 0.0       # Seconds to ramp from 1.0 → floor (0=instant, backwards compat)
        self.aim_y_reduce_settle_px: float = 0.0  # Skip suppression if |errorY| > this px (0=disabled)
        self.aim_y_vel_restore_px_s: float = 0.0  # Restore full Y if target vy > this px/s (0=disabled)

        # Target priority scoring
        self.target_priority_mode: str = "composite"      # "distance" | "confidence" | "composite"
        self.target_priority_confidence_weight: float = 0.75  # Weight for confidence in composite mode
        # Target proximity analysis (core/target_relations.py): an opt-in layer that rates how stable each
        # detection is and keeps the near/far order of two competing neighbours steady, feeding Composite.
        self.proximity_enabled: bool = False
        self.proximity_strength: int = 50          # % (0-100): how strongly it shifts the composite score
        self.proximity_compete_pct: int = 150      # % of a box width within which two detections compete
        self.proximity_dwell_ms: int = 120         # a near/far swap must hold this long

        # Confidence box color theme
        self.box_color_theme: str = "default"  # "default" | "cyan" | "red" | "yellow" | "white" | "purple"
        self.chroma_box_speed: float = 1.0  # rainbow cycle speed for in-FOV boxes

        # Tracer line from screen center to detected targets
        self.show_tracer_line: bool = True
        self.tracer_from_bottom: bool = False   # tracer starts at the bottom-center of the screen, not the crosshair

        # Raw-vs-predicted aim point marker — see aim_predicted_x/y below.
        # Diagnostic only: draws a second marker at the locked target's
        # post-prediction/Kalman point so the effect of prediction_enabled/
        # kalman_enabled is visible, distinct from the existing per-box aim
        # marker (which is always the raw, pre-prediction point).
        self.show_aim_prediction_marker: bool = True
        # Anchor prediction debug overlay (actual vs predicted box, centres,
        # direction, velocity, confidence). Off by default; nothing is built or
        # published for it while off — see anchor_debug below.
        self.show_anchor_debug: bool = False
        # Connecting line between the two competing detections (near / far colours). Off by default.
        self.show_target_link: bool = False
        # Visual debug (core/visual_debug.py): read-only coordinate / state / timing overlays. Everything is OFF by
        # default; the master switch gates all of it (nothing is built or collected while it is off).
        self.debug_visuals_enabled: bool = False
        self.debug_guides: bool = False           # raw-pixel view guides + transformed crosshair / ROI / FOV
        self.debug_readout: bool = False          # screen / window / DPI / offset numbers (+ live MAKCU path)
        self.debug_raw_vs_final: bool = False     # raw detector geometry vs what is drawn / predicted, OOB markers
        self.debug_labels: bool = False           # per-box id, age, V/E/C/S flags and why a box was rejected
        self.debug_timing: bool = False           # render fps / frame time / data rate / counters HUD
        self.debug_legend: bool = False           # colour key + the live thresholds behind it
        self.debug_opacity: int = 70              # 20-100 (%)
        # Where the four debug text panels sit: {panel: [fx, fy]} fractions of the free space (core/debug_layout.py);
        # a missing panel = its default corner. Dragged in the app's Move Panels editor or on the Web ESP page.
        self.debug_panel_positions: dict = {}
        # Runtime-only (unpersisted): the competing pair published by core/target_relations.py,
        # None or (near_x, near_y, far_x, far_y); cleared whenever no pair competes.
        self.target_link = None

        self.show_stick_gauge: bool = True  # vigem_network stick gauge on the overlays

        # Crosshair overlay
        self.show_crosshair: bool = False
        self.crosshair_style: str = "dot"         # "dot" | "cross"
        self.crosshair_color_r: int = 255
        self.crosshair_color_g: int = 255
        self.crosshair_color_b: int = 255
        self.crosshair_size: int = 4

        # 滑鼠控制方式
        self.mouse_move_method: str = "makcu"  # 滑鼠移動方式
        self.mouse_click_method: str = "mouse_event" # 滑鼠點擊方式
        self.arduino_com_port: str = ""              # Arduino Leonardo COM 埠
        self.makcu_com_port: str = ""                  # MAKCU KM Host COM 埠
        self.makcu_baud_rate: int = 4_000_000        # MAKCU 串列傳輸速率（使用官方 DE AD 幀序列切換至 4 Mbaud）
        self.arduino_baud_rate: int = 115200         # Arduino 串列傳輸速率

        # Xbox 360 虛擬手把設定
        self.xbox_sensitivity: float = 1.0          # 手把靈敏度 (0.1~5.0)
        self.xbox_deadzone: float = 0.05            # 手把死區 (0.0~0.5)

        # ViGEm Network (remote virtual Xbox via TCP)
        self.vigem_net_host: str = ""
        self.vigem_net_port: int = 5555
        self.vigem_net_token: str = ""
        self.vigem_net_sensitivity: float = 1.0
        self.vigem_net_input_deadzone: float = 0.02  # fraction of full stick treated as 0
        self.vigem_net_game_deadzone: float = 0.0    # game's own inner dead zone to skip past (0 = off)
        self.vigem_net_release_ms: int = 50          # recenter the stick this long after the last move
        # Runtime only (not in _FIELD_MAP): stick value last sent, -1..1
        self.vigem_stick_x: float = 0.0
        self.vigem_stick_y: float = 0.0
        # Mouse buttons pushed back by GamepadEnhancer on the vigem_network connection
        # (win_utils/vigem_network.py): one address/port/token for commands out and clicks in.
        self.remote_btn_enabled: bool = False
        self.remote_aim_button: str = "rmb"  # "off", "lmb", "rmb", "mmb", "side1", "side2"

        # 檢測設定
        # 偵測節流：
        # - detect_interval: 進入瞄準/需要即時反應時的間隔
        # - screenshot_interval: 螢幕截圖間隔（獨立於偵測間隔）
        # - 未瞄準但 keep_detecting=True 時的間隔：固定 50 ms（ai_loop.IDLE_DETECT_INTERVAL_S，不再可調）
        self.detect_interval: float = 0.01       # 秒，預設 10ms
        self.screenshot_interval: float = 0.01   # 秒，預設 10ms
        self.idle_detect_enabled: bool = False     # 是否啟用未瞄準時降低偵測頻率
        self.aim_toggle_key: int = 45       # Insert 鍵
        self.auto_fire_key2: int = 0x04     # 滑鼠中鍵
        
        # 自動開槍
        self.auto_fire_key: int = 0x06           # 滑鼠X2鍵
        self.always_auto_fire: bool = False      # 不按自動開槍鍵也持續自動開槍
        self.auto_fire_delay: float = 0.0        # 無延遲
        self.auto_fire_interval: float = 0.01    # 射擊間隔
        self.auto_fire_target_part: str = "both" # 可選: "head", "body", "both"
        self.auto_fire_spray: bool = False       # hold fire while the crosshair is on target

        # 保持檢測功能
        self.keep_detecting: bool = True   # 啟用保持檢測
        self.always_aim: bool = False      # 不按瞄準鍵也執行自動瞄準
        # Milliseconds after aim engages (aim key pressed / toggle on) before
        # any mouse movement is sent. 0 = aim immediately.
        self.aim_start_delay_ms: int = 0
        self.makcu_aim_button: str = "lmb"   # "lmb", "rmb", "mmb", or "off"
        self.makcu_aim_mode: str = "hold"    # "hold" = aim while held; "toggle" = click to toggle
        self.makcu_aim_active: bool = False  # runtime state — not serialized
        # Runtime only (not in _FIELD_MAP): True after the user pressed
        # Disconnect (Keys & HW or Web Control); stops the GUI's MAKCU
        # auto-connect and background retry until the next manual connect.
        self.makcu_user_disconnected: bool = False
        self.makcu_disengage_delay: float = 0.0  # seconds to keep aiming after releasing aim button (0 = off)
        # Optional button-driven Always Aim — a second, independent
        # activation path alongside the plain always_aim checkbox: "off"
        # keeps today's behavior (no button does anything extra); "lmb"/
        # "rmb"/"side1"/"side2" bind Always Aim to one of the MAKCU
        # stream's four physical buttons, held or toggled per
        # makcu_always_aim_mode. lmb/rmb overlap with makcu_aim_button's
        # own trigger-button choice is allowed on purpose (same "hold one
        # button to do both" precedent as AimKeys/auto_fire_key).
        self.makcu_always_aim_button: str = "off"  # "off", "lmb", "rmb", "mmb", "side1", or "side2"
        self.makcu_always_aim_mode: str = "hold"   # "hold" = aim while held; "toggle" = click to toggle
        self.makcu_always_aim_active: bool = False  # runtime state — not serialized
        # "serial" (USB COM) or "udp" (plaintext UDP to a MAKXD on Ethernet/Wi-Fi).
        self.makcu_connection: str = "serial"
        self.makcu_udp_host: str = ""
        self.makcu_udp_port: int = 8080
        # Read every hotkey (aim/toggle/auto-fire keys) through the MAKCU's own
        # button + keyboard streams in addition to Windows — needed on a 2-PC
        # setup, where this PC never sees the gaming PC's mouse/keyboard.
        # Keyboard keys need MAKCU V4 / MAKXD firmware.
        self.makcu_device_hotkeys: bool = False
        # Block the user's physical mouse movement while a target is locked.
        self.makcu_lock_physical_move: bool = False
        # Firmware-side mouse spread (0-100 %), applied live when enabled.
        self.makcu_mouse_spread_enabled: bool = False
        self.makcu_mouse_spread: int = 0
        self.fov_follow_mouse: bool = False # FOV 跟隨鼠標

        # 顯示開關
        self.show_fov: bool = True
        self.show_boxes: bool = True
        self.box_full_rect: bool = False
        self.box_line_thickness: int = 0       # px; 0 = auto (1-3 px by confidence)
        # Line widths (px, 1-10) of the FOV, Detection Range, Tracer Line and Predicted Aim
        # Point; the defaults are the widths the overlays always drew.
        self.fov_line_thickness: int = 2
        self.detect_range_line_thickness: int = 1
        self.tracer_line_thickness: int = 2
        self.aim_marker_line_thickness: int = 2
        self.box_corner_length_pct: int = 0    # % of shorter side; 0 = auto (15%, 6-24 px)
        self.show_detect_range: bool = True
        self.show_status_panel: bool = True
        self.status_panel_show_auto_aim: bool = True
        self.status_panel_show_aim_toggle: bool = True
        self.status_panel_show_preset_config: bool = True
        self.status_panel_show_model: bool = True
        self.status_panel_show_mouse_move: bool = False
        self.status_panel_show_mouse_click: bool = False
        self.status_panel_show_screenshot_method: bool = True
        self.status_panel_show_screenshot_fps: bool = True
        self.status_panel_show_detection_fps: bool = True
        # NVIDIA GPU section of the status panel (core/gpu_monitor.py):
        # master switch (off by default), one switch per sensor, poll rate.
        self.status_panel_show_gpu: bool = False
        self.status_panel_gpu_temp: bool = True
        self.status_panel_gpu_hotspot: bool = True
        self.status_panel_gpu_util: bool = True
        self.status_panel_gpu_vram: bool = True
        self.status_panel_gpu_fan: bool = True
        self.status_panel_gpu_core_clock: bool = True
        self.status_panel_gpu_mem_clock: bool = True
        self.status_panel_gpu_power: bool = True
        self.status_panel_gpu_voltage: bool = True
        self.status_panel_gpu_interval_ms: int = 1000
        self.show_console: bool = True  # 終端視窗

        # Name of the most recently loaded/saved aim preset or full config
        # (ConfigManager, aim_only=True/False respectively) — surfaced on
        # the status panel so it's visible which one is currently active.
        # Set by ConfigManager.load_config()/save_config(), not derived
        # every frame like e.g. fov_effective_size, so persisting it (unlike
        # those runtime-only fields) is meaningful: it survives a restart.
        # A full-config load also clears active_preset_name, since loading
        # one can silently override aim/tracking fields a preset previously
        # set — see config_manager.py's load_config() docstring. Known gap:
        # renaming/deleting the currently-active preset/config via
        # rename_config()/delete_config() (name-only, no live Config
        # reference) does not update or clear this — it goes stale until
        # the next load.
        self.active_preset_name: str = ""
        self.active_config_name: str = ""

        # 主題設定
        self.dark_mode: bool = False  # 深色主題
        # Global "Show advanced settings" switch (Qt pages + Web Control). Hides cards only — every
        # hidden setting keeps its value. Fresh installs start without them; a config.json written
        # before the switch existed loads as True (load_config) so nobody's view changes.
        self.show_advanced_settings: bool = False
        # Interface look: accent colour (#RRGGBB, drives sliders/switches/nav capsule), animation switch
        # (off = every transition is instant) and where the floating navigation pill docks ('top' | 'left').
        self.accent_color: str = DEFAULT_ACCENT_COLOR
        self.ui_animations: bool = True
        self.nav_dock: str = 'top'
        self.ui_style: str = 'glass'          # 'glass' (default) / 'classic'; read once at start-up

        # Acrylic 毛玻璃效果專用設置
        self.enable_acrylic: bool = True
        self.acrylic_window_alpha: int = 187  # 0-255, 視窗底層不透明度 (約 73%)
        self.acrylic_element_alpha: int = 25   # 0-255, UI 元素不透明度 (約 10%)
        
        # 優化：性能相關設置
        self.max_queue_size: int = 1        # 減少隊列大小，降低延遲

        # TensorRT FP16 加速（需要 NVIDIA GPU 及 TensorRT 安裝）
        self.trt_fp16_enabled: bool = False

        # CUDA IO Binding 零拷貝推理（僅 CUDA provider 有效）

        # Kalman filter aim-point smoother — independent toggle from
        # prediction_enabled (VelocityPredictor); both can run together
        # (velocity prediction extrapolates ahead, Kalman then smooths it)
        self.kalman_enabled: bool = False
        self.kalman_process_noise: float = 0.01   # lower = smoother / lags more
        self.kalman_measurement_noise: float = 0.1  # lower = reacts faster / noisier

        # Frame skip gate

        # Camera motion compensation — subtract per-frame global scene shift before PID
        self.cam_motion_comp_enabled: bool = False

        # 速度預測瞄準（基於歷史位置估算目標未來位置）
        self.prediction_enabled: bool = False
        self.prediction_horizon_ms: float = 10.0    # 預測時間窗口 (ms)
        self.prediction_max_velocity: float = 1200.0  # 最大有效速度 (px/s)
        self.prediction_history_len: int = 3         # 歷史點數量
        self.prediction_adaptive_lead: bool = False
        # Quadratic-fit acceleration term of the lead (noise-gated; core/target_predictor.py), 0 = off.
        self.prediction_accel_comp: int = 0
        # Recoil pattern (core/recoil_pattern.py): per-weapon pull-down added to the aim output while firing, off by default.
        self.recoil_enabled: bool = False
        self.recoil_strength: int = 100                     # % of the profile's pattern (0-200)
        self.recoil_on_target: bool = True                  # add the pattern while a target is being aimed at (off = only without target)
        self.recoil_without_target: bool = False            # keep compensating while aim is engaged but no target is in view
        self.recoil_scale: float = 1.0                      # counts per pattern unit (imported data is in normalized units)
        # Runtime-only: the detected weapon context (core/weapon_context.py Context) or None, and whether the fire button is held.
        self.recoil_context = None
        self.fire_active: bool = False
        # Velocity-estimate refinements — all off by default so existing
        # configs keep their current prediction feel until opted in.
        self.prediction_capture_timestamps: bool = False  # time samples by frame capture, not processing
        self.prediction_lsq_fit: bool = False             # least-squares velocity over the whole history
        self.prediction_velocity_deadzone_px_s: float = 0.0  # soft-zero speeds below this (0 = off)

        # Anchor prediction — an additive layer that predicts the locked
        # target's future box and feeds the Adaptive/Dynamic FOV and lock
        # association (core/anchor_prediction.py). Off by default: with
        # anchor_enabled False nothing below is ever read and the app behaves
        # exactly as before.
        self.anchor_enabled: bool = False
        self.anchor_mode: str = 'adaptive'            # disabled | linear | velocity_accel | smoothed | adaptive
        self.anchor_horizon_ms: float = 100.0         # how far ahead to predict (20-500)
        self.anchor_strength: float = 1.0             # scales the predicted displacement (0-1.5)
        self.anchor_velocity_smoothing: float = 0.4   # velocity/acceleration EMA time constant (0-1 -> 20-220 ms)
        self.anchor_accel_comp: float = 0.35          # weight of the acceleration term (0 = off)
        self.anchor_confidence_threshold: float = 0.35  # below this the lead is zero
        self.anchor_history_len: int = 6              # samples used by the estimator (4-12)
        self.anchor_max_distance_pct: float = 25.0    # lead cap, % of the configured FOV's shorter side (0 = none)
        self.anchor_fov_influence_adaptive: float = 0.5   # how much the prediction nudges Adaptive FOV (0-1)
        self.anchor_fov_influence_dynamic: float = 0.5    # how much the prediction nudges Dynamic FOV (0-1)

        # 目標鎖定（Sticky Lock）
        self.sticky_lock_enabled: bool = False
        # Time-based tracking (replaces counting frames). The old `tracking.sticky_lock.decay_frames`
        # key is only read as a migration source in from_dict() and is no longer written.
        self.lock_persistence_ms: int = 250       # grace period: aim state held across missed detections
        self.lost_target_timeout_ms: int = 1500   # unseen this long -> lock released, target forgotten
        self.min_lock_duration_ms: int = 150      # a lock can't be switched away from sooner than this
        self.target_switch_threshold: float = 0.35  # score advantage (0-1) a rival needs to take over
        self.reacquire_radius_px: int = 150       # how far from the last known position the same target may reappear
        self.tracking_confidence: float = 0.0     # min confidence to KEEP a lock; 0 = same as min_confidence

        # FOV filter mode
        self.fov_circle_filter_enabled: bool = False  # circular FOV test instead of square

        # Web ESP overlay — stream detection state to a browser Canvas renderer over LAN
        self.web_esp_enabled: bool = False
        self.web_esp_http_port: int = 8080   # static page server
        self.web_esp_ws_port: int = 8765     # state broadcast websocket
        self.web_esp_fps: int = 60           # broadcast tick rate (latest-state wins)

        # Web Control — a *control-plane* LAN server (unlike Web ESP above,
        # which is read-only telemetry): lets a browser call the same
        # main-function actions the Qt GUI does (see core/app_controller.py).
        # Because it can mutate state rather than just observe it, it is
        # gated by a shared token (web_control_token) checked on every
        # request — see core/web_control_server.py.
        self.web_control_enabled: bool = False
        self.web_control_port: int = 8090
        # Empty until the feature is first enabled — web_control_server.start()
        # (and the GUI's enable toggle) generate one via secrets.token_urlsafe()
        # the first time it's needed, then persist it here so it survives restarts.
        self.web_control_token: str = ""
        # 5 quick-load preset slots shown in the web control client's
        # sidebar (below Status) — each entry is either "" (unassigned) or
        # the name of a saved aim preset (see config_manager.py's
        # ConfigManager). Web-Control-only UI state, not aim behavior
        # itself, which is why this lives under web_control.* rather than
        # aim.*/tracking.* — it must never be captured inside an aim
        # preset's own saved data.
        self.preset_slots: List[str] = ["", "", "", "", ""]

        # Aim shaping (ported from Someone_idea)
        self.max_move_per_frame_px: float = 85.0

        # Semantic false-positive filter (ported from Someone_idea)
        self.detect_semantic_filter_enabled: bool = False
        # Minimum-geometry layer of the semantic filter (detection_semantics.py).
        # 0 = disabled (matches pre-existing behavior); not yet exposed in the
        # GUI, but now a real persisted field instead of an unreachable default.

        # 供 _draw_overlay 使用的鎖定框顯示狀態（由 process_aiming 更新）
        self.display_locked_box: list | None = None
        self.display_locked_box_is_decaying: bool = False

        # Runtime-only (unpersisted, same pattern as fov_effective_size) —
        # the locked target's aim point AFTER cam-drift compensation and
        # prediction/Kalman smoothing, published every frame process_aiming()
        # runs one of those. overlay.py draws this as a second marker,
        # distinct from its own always-raw per-box marker, so the two are
        # visually comparable. aim_prediction_active is False (and the x/y
        # fields go stale, same staleness contract as display_locked_box
        # during a sticky-lock decay window) whenever prediction_enabled and
        # kalman_enabled are both off, or the lock is fully released.
        self.aim_predicted_x: float = 0.0
        self.aim_predicted_y: float = 0.0
        self.aim_prediction_active: bool = False
        # Anchor debug snapshot (runtime-only): None, or a 15-tuple
        # (x1,y1,x2,y2, px1,py1,px2,py2, cx,cy, pcx,pcy, vx,vy, confidence) of the
        # actual box, the predicted box, their centres, velocity and confidence.
        # Published only while show_anchor_debug is on; cleared on lock loss.
        self.anchor_debug = None

        # 延遲/性能統計（預設關閉，避免輸出干擾）
        self.enable_latency_stats: bool = False
        self.latency_stats_interval: float = 1.0  # 秒

        # 供統計使用的時間戳（由不同線程更新）
        self.last_detection_time: float = 0.0
        self.last_overlay_update_time: float = 0.0

        # FPS 計數器（運行期狀態，不寫入配置檔）
        self.screenshot_frame_count: int = 0
        self.detection_frame_count: int = 0
        self.latest_boxes: List[List[float]] = []
        self.latest_confidences: List[float] = []
        # Unreduced by single_target_mode — same set the in-game overlay draws.
        # Web ESP reads this instead of latest_boxes so it shows every detection
        # regardless of single-target aiming mode.
        self.latest_all_boxes: List[List[float]] = []
        self.latest_all_confidences: List[float] = []

        # Runtime-only flags — never persisted to config.json
        # Set to True to pause inference without stopping threads or closing UI
        self.inference_paused: bool = False
        # Nominal FPS of the active capture source (UVC/NDI reports this;
        # screen capture uses monitor refresh rate or measured rate)
        self.source_nominal_fps: float = 0.0
        self.udp_recv_fps: float = 0.0        # raw assembled-frame rate from UDP sender
        self.udp_dropped_fps: float = 0.0     # incomplete frames evicted/sec (packet loss)
        self.udp_stats: dict = {}             # runtime: UdpJpegReceiver.snapshot_stats() (Speed Test UDP block)
        self.udp_stats_t: float = 0.0         # runtime: perf_counter() when udp_stats was published
        self.pipeline_stats: dict = {}        # runtime: per-stage timing summary (core/pipeline_stats.py)
        self.pipeline_stats_t: float = 0.0    # runtime: perf_counter() when pipeline_stats was published

        # Secondary inference (V1 = PaddleOCR, V2 = ONNX HUD detector)
        self.second_inference_mode: str = "off"          # "off" | "v1_ocr" | "v2_onnx"
        self.second_inference_fps: int = 2               # scan rate (1-10 FPS)
        self.hud_model_path: str = ""                    # relative path to V2 .onnx inside Model_Hud/
        self.hud_confidence: float = 0.10                # V2 minimum detection confidence
        self.hud_game: str = "Apex Legends"              # selected game profile key from game.json
        self.hud_roi_coords: str = "1490,953,1870,1041"  # HUD ROI as "x1,y1,x2,y2" (from game.json)
        # Dedicated second UDP stream for the HUD strip — for a 2PC/OBS setup
        # where the main `screenshot_method == 'udp'` stream is itself already
        # a small center crop (e.g. a 640x640 aim FOV) that excludes the HUD
        # region entirely. When enabled, a *second* udp_stream_filter OBS
        # filter instance (independent crop rect + independent target port,
        # stacked on the same source) sends the HUD strip to its own port,
        # and hud_inference.py reads it directly instead of cropping
        # hud_roi_coords out of the shared screen_capture preview frame
        # (which, in that setup, never contains the HUD pixels at all).
        # No effect on mss/dxcam/uvc/ndi, or on a udp stream sent uncropped.
        self.hud_udp_enabled: bool = False
        self.hud_udp_bind_ip: str = "0.0.0.0"
        self.hud_udp_bind_port: int = 5601
        # Same idea for OCR1 (V1): its own UDP stream from the OBS "Weapon HUD"
        # filter, already cropped to the weapon HUD. Port differs from the
        # main (5600) and V2 HUD (5601) streams. ocr_roi_coords is the crop
        # applied to the shared capture frame when this stream is off.
        self.ocr_udp_enabled: bool = False
        self.ocr_udp_bind_ip: str = "0.0.0.0"
        self.ocr_udp_bind_port: int = 5602

        # Data collection: save copies of the raw captured frame to user/data_collection/<dd-mm-yy>/ (see
        # core/data_collection.py). `enabled` and the counters are runtime only (never persisted), so a recording
        # can never start by itself after a restart.
        self.data_collection_enabled: bool = False
        # Mouse Profile (Keys & HW -> Mouse Profile tab; core/mouse_profile.py): the active stored profile and the
        # last-used recorder settings. Qt-only; the active name refers to a local file, so it is kept out of snapshots.
        self.mouse_profile_active: str = ""
        self.mouse_profile_theme: str = "range_grid"       # range_grid | flick_arena | track_lab
        self.mouse_profile_duration_s: int = 30
        self.mouse_profile_cursor_scale: float = 1.0       # virtual cursor px per mouse count
        self.mouse_profile_target: str = 'auto'            # where Record runs: 'auto' / 'local' (this PC) / 'web' (overlay page)
        self.mouse_profile_input: str = 'auto'             # web recorder movement source: 'auto' / 'browser' (page captures) / 'makcu' (km.getpos estimate)
        self.data_collection_name: str = ""                 # "" = a random name per run
        self.data_collection_interval_ms: int = 1000
        self.data_collection_start_delay_s: float = 0.0     # wait after the aim key engages
        self.data_collection_skip_unchanged: bool = True
        self.data_collection_change_pct: float = 2.0
        self.data_collection_min_confidence: int = 0        # % (0 = off): best detection must reach it
        self.data_collection_only_while_aiming: bool = True
        self.data_collection_format: str = "png"            # 'png' | 'jpg'
        self.data_collection_jpg_quality: int = 90
        self.data_collection_max_images: int = 5000         # 0 = unlimited
        self.data_collection_min_free_gb: float = 2.0       # 0 = no disk guard
        self.data_collection_count: int = 0                 # runtime: images saved this run
        self.data_collection_status: str = ""               # runtime: one-line state for the GUI
        self.data_collection_folder: str = ""               # runtime: the folder being written
        self.ocr_roi_coords: str = "1500,954,1869,1057"  # OCR1 crop "x1,y1,x2,y2"

        # Humanization post-processing layer (operates only on final dx/dy output)
        self.humanization: HumanizationConfig = HumanizationConfig()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize persisted config into the grouped JSON schema (config_version 3).

        State flags (STATE_FIELDS) are written to state.json instead and are
        intentionally excluded here.
        """
        out: Dict[str, Any] = {'config_version': self.config_version}
        for attr, path in _FIELD_MAP.items():
            val = getattr(self, attr)
            if attr in ('model_path', 'hud_model_path') and isinstance(val, str):
                val = val.replace('\\', '/')  # one separator style in the file
            _set_path(out, path, val)
        # Crosshair RGB triplet → single [r, g, b] array.
        _set_path(out, 'display.crosshair.color',
                  [self.crosshair_color_r, self.crosshair_color_g, self.crosshair_color_b])
        out['humanization'] = dataclasses.asdict(self.humanization)
        return out

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Load config from either the grouped (v2) or legacy flat (v1) JSON.

        Each field is read from its nested path first, then falls back to the
        flat key — so old flat config.json files load transparently (the
        dual-read is the migration).
        """
        for attr, path in _FIELD_MAP.items():
            val = _get_path(data, path)
            if val is _MISSING and attr in _V2_PATHS:
                val = _get_path(data, _V2_PATHS[attr])  # v2 layout fallback
            if val is _MISSING:
                val = data.get(attr, _MISSING)  # legacy flat fallback
            if val is not _MISSING and hasattr(self, attr):
                expected = type(getattr(self, attr))
                if expected in (int, float, bool, str) and not isinstance(val, expected):
                    try:
                        val = _coerce_bool(val) if expected is bool else expected(val)
                    except (ValueError, TypeError):
                        logger.warning("Config field '%s': could not coerce %r to %s, using default",
                                       attr, val, expected.__name__)
                        continue
                setattr(self, attr, val)

        # Pre-feature files: keep their old behaviour instead of silently
        # switching to the new defaults.
        if (_get_path(data, 'aim.fov_reduce.mode') is _MISSING
                and _get_path(data, 'aim.fov_reduce.enabled') is not _MISSING
                and self.fov_reduce_on_target_enabled):
            self.fov_shrink_mode = 'fixed'          # the old linear ramp
            self.fov_expand_delay_ms = 0            # old behaviour: instant full size on loss
            self.fov_recovery_duration_ms = 0
        if _get_path(data, 'tracking.sticky_lock.persistence_ms') is _MISSING:
            legacy_frames = _get_path(data, 'tracking.sticky_lock.decay_frames')
            if legacy_frames is not _MISSING:
                try:  # frames -> time at the 60 FPS the old default assumed
                    self.lock_persistence_ms = int(round(float(legacy_frames) * 1000.0 / 60.0))
                except (TypeError, ValueError):
                    pass

        # Retired Anchor options (a one-off fold at load; see migrate_anchor_settings()).
        if self.afov_position == 'custom':           # was the centre with only the offsets deciding
            self.afov_position = 'center'
        def _legacy_num(path):
            v = _get_path(data, path)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
        mx, my = _legacy_num('aim.fov_anchor.manual_x'), _legacy_num('aim.fov_anchor.manual_y')
        if self.afov_source == 'manual' and (mx or my) and not (self.afov_offset_x or self.afov_offset_y):
            self.afov_offset_x, self.afov_offset_y = int(mx or 0), int(my or 0)   # manual X/Y = the offset pair
        migrate_anchor_settings(self)
        if self.aim_part == 'center':               # "Smart (Center-mass)" was Custom at a different default
            self.aim_part = 'custom'

        # Crosshair color: nested [r, g, b], else legacy flat r/g/b.
        # Each channel is parsed on its own and clamped to 0-255; a bad value
        # keeps the current one instead of crashing startup.
        color = _get_path(data, 'display.crosshair.color')
        keys = ('crosshair_color_r', 'crosshair_color_g', 'crosshair_color_b')
        if isinstance(color, (list, tuple)) and len(color) >= 3:
            channels = dict(zip(keys, color[:3]))
        else:
            channels = {k: data[k] for k in keys if k in data}
        for k, v in channels.items():
            try:
                setattr(self, k, max(0, min(255, int(v))))
            except (TypeError, ValueError, OverflowError):
                logger.warning("Config field '%s': invalid colour value %r, keeping %s",
                               k, v, getattr(self, k))

        # Humanization dataclass — update in place, ignore unknown keys.
        hud = data.get('humanization')
        if isinstance(hud, dict):
            for hk, hv in hud.items():
                if hasattr(self.humanization, hk):
                    setattr(self.humanization, hk, hv)
            _sanitize_humanization(self.humanization)     # a hand-edited / imported value of the wrong type or range

        # Legacy state fields (back-compat; canonical source is state.json):
        # flat keys, and the grouped spots config.json used before.
        for f in STATE_FIELDS:
            if f in data and hasattr(self, f):
                setattr(self, f, data[f])
        for f, path in _LEGACY_STATE_PATHS.items():
            val = _get_path(data, path)
            if val is not _MISSING:
                setattr(self, f, val)


def snapshot_copy(config_instance, attempts: int = 6):
    """A deep copy of a live Config, for "what would happen if" questions (preset diffs, TensorRT-build checks).

    Other threads keep setting attributes on the shared instance, and the first assignment to a not-yet-existing
    runtime attribute changes the size of its ``__dict__`` while ``copy.deepcopy`` iterates it: a rare
    ``RuntimeError: dictionary changed size during iteration`` that surfaced as an intermittent HTTP 500 from the
    web model switch. The copy is simply retried (it takes well under a millisecond).
    """
    import copy
    last: Optional[BaseException] = None
    for _ in range(max(1, attempts)):
        try:
            return copy.deepcopy(config_instance)
        except RuntimeError as exc:
            last = exc
            time.sleep(0.002)
    assert last is not None
    raise last


def _state_path_for(config_path: str) -> str:
    """Return the state.json path that lives alongside the given config file."""
    return os.path.join(os.path.dirname(config_path), 'state.json')


# Serializes the temp-file-then-replace swap inside this process. Saves now come from more than one thread (the GUI
# thread at exit, Web Control request threads for preset slots / finished builds / restarts), and two of them used to
# share one ``config.json.tmp``: the second ``open(..., 'w')`` truncated the first one's file mid-write and its
# ``os.replace`` then failed with FileNotFoundError (measured: 71 failures in 600 racing saves, and a reader saw a
# half-written config.json). Another Axiom *process* is kept apart by the pid in the temp name below.
_ATOMIC_WRITE_LOCK = threading.Lock()


def _atomic_write_text(filepath: str, text: str) -> None:
    """Write `text` to `filepath` so a crash/kill/power loss can never leave a
    truncated file behind.

    The content is written to a sibling temp file, flushed and fsynced, then
    swapped in with os.replace() (atomic on both Windows and POSIX when source
    and target are on the same volume — they are, being siblings). The old
    behaviour, ``open(filepath, 'w')`` + ``json.dump``, truncated the live file
    *before* writing anything, so an interruption (or an exception while
    serializing) left a 0-byte/partial config.json.

    The temp name carries this process id and the whole write+swap runs under a
    lock, so concurrent savers (threads here, or a second Axiom process) can
    never write to the same temp file; the last swap wins, and every swap is
    whole.
    """
    tmp_path = f"{filepath}.{os.getpid()}.tmp"
    with _ATOMIC_WRITE_LOCK:
        try:
            with open(tmp_path, 'w', encoding='utf-8') as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, filepath)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise


def _quarantine_unreadable_file(filepath: str) -> str | None:
    """Move a config file that could not be parsed aside instead of leaving it
    to be silently overwritten.

    load_config() falls back to defaults when the file is unreadable, and
    main.py saves the live config again on shutdown — which used to replace
    the user's (possibly hand-recoverable) file with defaults and leave no
    trace. Renaming it to ``<name>.corrupt-<unix time>`` keeps the bytes. An
    empty file has nothing to recover and is left alone. Returns the new path,
    or None if nothing was moved.
    """
    try:
        if os.path.getsize(filepath) == 0:
            return None
        backup = f"{filepath}.corrupt-{int(time.time())}"
        os.replace(filepath, backup)
        logger.warning("Unreadable config moved aside to %s", backup)
        return backup
    except OSError as e:
        logger.error("Could not preserve unreadable config %s: %s", filepath, e)
        return None


def save_state(config_instance: Config, filepath: Optional[str] = None) -> bool:
    """Persist one-time app state (STATE_FIELDS) to state.json (default: user/state.json)."""
    filepath = filepath or user_path('state.json')
    try:
        data = {f: getattr(config_instance, f) for f in STATE_FIELDS}
        _atomic_write_text(filepath, json.dumps(data, ensure_ascii=False, indent=2))
        return True
    except (OSError, TypeError, ValueError) as e:
        logger.error("State save failed: %s", e)
        return False


def load_state(config_instance: Config, filepath: Optional[str] = None) -> bool:
    """Load one-time app state from state.json (overrides any inline values)."""
    filepath = filepath or user_path('state.json')
    if not os.path.exists(filepath):
        return False
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for f_name in STATE_FIELDS:
            if f_name in data and hasattr(config_instance, f_name):
                setattr(config_instance, f_name, data[f_name])
        return True
    except (OSError, json.JSONDecodeError) as e:
        logger.error("State load failed: %s", e)
        return False


def save_config(config_instance: Config, filepath: Optional[str] = None, quiet: bool = False) -> bool:
    """
    將配置儲存到 JSON 檔案 (default: user/config.json — see core/paths.py)

    Writes the grouped (v2) schema via to_dict() — no stale keys survive. One-time
    app state goes to state.json, and language preference to language.json, so
    config.json holds only user settings. ``quiet`` logs the success at DEBUG (the autosave thread calls
    this every few seconds while settings are being changed).
    """
    filepath = filepath or user_path('config.json')
    try:
        # Serialize fully first, then swap the file in atomically — a failure
        # at either step leaves the existing config.json untouched.
        _atomic_write_text(
            filepath,
            json.dumps(config_instance.to_dict(), ensure_ascii=False, indent=2),
        )
        save_state(config_instance, _state_path_for(filepath))
        logger.log(logging.DEBUG if quiet else logging.INFO, "Config saved")
        return True
    except OSError as e:
        logger.error("Config save failed (IO): %s", e)
        return False
    except (TypeError, ValueError) as e:
        logger.error("Config save failed (serialization): %s", e)
        return False


def _migrate_config(data: dict) -> dict:
    """Apply forward migrations keyed by config_version.

    When a field is renamed or removed, add a block here and bump
    config_version in Config.__init__. The migrated dict is passed to
    from_dict(), so field names must match the current schema on exit.
    """
    # Example (not yet needed):
    # if data.get('config_version', 0) < 2:
    #     data['new_field'] = data.pop('old_field', default_value)
    #     data['config_version'] = 2
    return data


def validate_config(config_instance: Config) -> None:
    """Clamp/repair every field with a validator. Run after any load that
    applies outside data: config.json (load_config) and preset/config
    snapshots (ConfigManager.load_config)."""
    # 向後兼容：確保檢測間隔在合理範圍內 (1-100ms)
    _validate_detect_interval(config_instance)

    # 向後兼容：確保截圖間隔在合理範圍內 (1-100ms)
    _validate_screenshot_interval(config_instance)


    # 向後兼容：修正截圖方式
    _validate_screenshot_method(config_instance)

    # 向後兼容：修正滑鼠移動方式
    _validate_mouse_method(config_instance)
    _validate_aim_math(config_instance)
    _validate_anchor(config_instance)
    _validate_anchor_fov(config_instance)
    _validate_tracking(config_instance)
    _validate_box_style(config_instance)
    _validate_web_esp(config_instance)
    _validate_ocr_stream(config_instance)
    _validate_gpu_monitor(config_instance)
    _validate_data_collection(config_instance)
    _validate_mouse_profile(config_instance)
    _validate_ui_look(config_instance)
    _validate_debug_visuals(config_instance)
    _sanitize_humanization(config_instance.humanization)
    _validate_list_fields(config_instance)

    # 向後兼容：修正推理後端選擇
    _validate_inference_backend(config_instance)
    _validate_thread_priority(config_instance)
    _validate_switch_interval(config_instance)

    # 向後兼容：確保偵測範圍在合理範圍內
    _validate_detect_range_size(config_instance)

    # 向後兼容：確保 UDP 接收緩衝區大於單一資料包最大值
    _validate_udp_recv_buffer_size(config_instance)

    _validate_queue_and_confidence(config_instance)


def load_config(config_instance: Config, filepath: Optional[str] = None) -> bool:
    """
    從 JSON 檔案載入配置
    
    Args:
        config_instance: Config 實例
        filepath: 載入路徑 (default: user/config.json — see core/paths.py)

    Returns:
        是否成功載入
    """
    filepath = filepath or user_path('config.json')
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, dict):
            # Valid JSON but not a settings object (e.g. a list) — treat it
            # like any other unreadable file rather than crashing at startup.
            logger.error("Config load failed: top-level JSON value is %s, expected an object",
                         type(data).__name__)
            _quarantine_unreadable_file(filepath)
            return False

        data = _migrate_config(data)
        config_instance.from_dict(data)
        if _get_path(data, 'ui.show_advanced_settings') is _MISSING and data:
            # An existing file from before the switch existed: keep everything visible, as it was.
            # (Only here, not in from_dict(): presets and snapshots also go through from_dict and
            # must never flip the user's own view.)
            config_instance.show_advanced_settings = True

        # One-time app state lives in state.json (overrides any legacy inline values).
        load_state(config_instance, _state_path_for(filepath))

        validate_config(config_instance)

        logger.info("Config loaded")
        return True
        
    except FileNotFoundError:
        logger.info("Config file not found, using defaults")
        load_state(config_instance, _state_path_for(filepath))  # state.json may persist independently
        return False
    except json.JSONDecodeError as e:
        logger.error("Config load failed (JSON error): %s", e)
        _quarantine_unreadable_file(filepath)
        return False
    except OSError as e:
        logger.error("Config load failed (IO): %s", e)
        return False


# ── typed repair of the fields that don't go through the scalar coercion in from_dict() ──────────────────────────
# Scalars (int / float / bool / str attributes) are coerced to their declared type when loaded. Two things were not:
# the humanization dataclass (``intensity: "loud"`` and ``enabled: "maybe"`` both loaded) and the list fields
# (``null`` or a string left AimKeys / aim_target_class_ids as something the rest of the code cannot index).

_HUMANIZATION_RANGES = {
    "intensity": (0.0, 1.0),
    "micro_jitter_base": (0.0, 2.0),
    "micro_jitter_scale": (0.0, 0.2),
    "motion_variation_range": (0.0, 0.2),
    "speed_shaping_low": (0.0, 20.0),
    "speed_shaping_high": (0.0, 50.0),
    "speed_shaping_low_factor": (0.0, 1.0),
}


def _number_or_none(value) -> Optional[float]:
    """A finite float from an int / float / numeric string; None for anything else (bool, NaN, text, None)."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bool_or_default(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return default


def _as_int(value) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    number = _number_or_none(value)
    return int(number) if number is not None and number == int(number) else None


def _sanitize_humanization(h) -> None:
    """Every field of the humanization block back to its declared type; junk becomes the default, numbers are
    clamped to what the UI offers (a NaN or 1e9 here would otherwise reach the mouse deltas)."""
    defaults = HumanizationConfig()
    for f in dataclasses.fields(HumanizationConfig):
        default = getattr(defaults, f.name)
        value = getattr(h, f.name, default)
        if isinstance(default, bool):
            value = _bool_or_default(value, default)
        elif isinstance(default, (int, float)):
            number = _number_or_none(value)
            if number is None:
                value = default
            else:
                lo, hi = _HUMANIZATION_RANGES.get(f.name, (-math.inf, math.inf))
                value = type(default)(min(hi, max(lo, number)))
        elif isinstance(default, str) and not isinstance(value, str):
            value = default
        setattr(h, f.name, value)


_DEFAULT_AIM_KEYS = (0x01, 0x06, 0x02)


def _validate_list_fields(config: Config) -> None:
    """AimKeys is exactly three virtual-key codes (0 = unbound); aim_target_class_ids a list of class ids ([] = all)."""
    keys = getattr(config, 'AimKeys', None)
    cleaned = []
    for i, default in enumerate(_DEFAULT_AIM_KEYS):
        value = _as_int(keys[i]) if isinstance(keys, (list, tuple)) and i < len(keys) else None
        cleaned.append(value if value is not None and 0 <= value <= 255 else default)
    config.AimKeys = cleaned

    ids = getattr(config, 'aim_target_class_ids', None)
    result: list = []
    if isinstance(ids, (list, tuple)):
        for raw in ids:
            value = _as_int(raw)
            if value is not None and 0 <= value < 10000 and value not in result:
                result.append(value)
    config.aim_target_class_ids = result


def _validate_detect_interval(config: Config) -> None:
    """驗證並修正檢測間隔"""
    detect_interval_ms = config.detect_interval * 1000
    if detect_interval_ms < 1:
        config.detect_interval = 0.001  # 1ms
        logger.warning("[Config] detect_interval too small, clamped to 1ms")
    elif detect_interval_ms > 100:
        config.detect_interval = 0.1  # 100ms
        logger.warning("[Config] detect_interval too large, clamped to 100ms")


def _validate_screenshot_interval(config: Config) -> None:
    """驗證並修正截圖間隔"""
    screenshot_interval_ms = getattr(config, 'screenshot_interval', getattr(config, 'detect_interval', 0.008)) * 1000
    if screenshot_interval_ms < 1:
        config.screenshot_interval = 0.001  # 1ms
        logger.warning("[Config] screenshot_interval too small, clamped to 1ms")
    elif screenshot_interval_ms > 100:
        config.screenshot_interval = 0.1  # 100ms
        logger.warning("[Config] screenshot_interval too large, clamped to 100ms")


def _validate_udp_recv_buffer_size(config: Config) -> None:
    """Keep udp_recv_buffer_size at or above the largest datagram the OBS
    sender can emit.

    This is the size passed to ``socket.recvfrom()``. UDP is message-oriented:
    if the buffer is smaller than the arriving datagram, the OS delivers only
    that many bytes and **silently discards the rest** — no error, no short-read
    signal. The truncated payload still satisfies the receiver's completeness
    check (which counts chunks, not bytes), so the corruption survives all the
    way to ``cv2.imdecode`` and surfaces as unexplained decode failures rather
    than anything pointing back at this setting.

    The sender's ceiling is ``UDP_HEADER_SIZE + UDP_MAX_PAYLOAD`` = 14 + 60000
    (see udp_stream_filter.cpp); round up to 65536, which is also the maximum a
    single UDP datagram can be, so this can never be the limiting factor.
    """
    minimum = 65536
    try:
        raw = int(getattr(config, 'udp_recv_buffer_size', minimum))
    except (TypeError, ValueError):
        raw = minimum
    if raw < minimum:
        config.udp_recv_buffer_size = minimum
        logger.warning(
            "[Config] udp_recv_buffer_size %d is below the %d-byte maximum datagram "
            "the sender can emit — raised to %d. Values below this silently "
            "truncate frames instead of erroring.",
            raw, minimum, minimum,
        )
    else:
        config.udp_recv_buffer_size = raw


AIM_START_DELAY_MAX_MS = 1000

# Capture sources that are not the local desktop: the cursor position is meaningless against a
# UVC / NDI / UDP feed, so "FOV follows mouse" can never apply to them.
EXTERNAL_CAPTURE_METHODS = ('uvc', 'ndi', 'udp')


def _validate_queue_and_confidence(config: Config) -> None:
    """max_queue_size sizes the overlay/auto-fire result queues (main.py):
    queue.Queue treats <= 0 as *unbounded*, and update_queues() only evicts
    when full(), so a 0 would let stale results pile up behind the newest.
    min_confidence outside [0, 1] makes the detector accept everything (< 0)
    or nothing (> 1). aim_start_delay_ms is clamped to [0, AIM_START_DELAY_MAX_MS]."""
    try:
        size = int(getattr(config, 'max_queue_size', 1))
    except (TypeError, ValueError):
        size = 1
    if size < 1:
        logger.warning("[Config] max_queue_size %d is invalid (must be >= 1) — using 1", size)
        size = 1
    config.max_queue_size = size

    try:
        delay_ms = int(getattr(config, 'aim_start_delay_ms', 0))
    except (TypeError, ValueError):
        delay_ms = 0
    config.aim_start_delay_ms = max(0, min(AIM_START_DELAY_MAX_MS, delay_ms))

    try:
        conf = float(getattr(config, 'min_confidence', 0.8))
    except (TypeError, ValueError):
        conf = 0.8
    if conf != conf or conf in (float('inf'), float('-inf')):
        logger.warning("[Config] min_confidence %r is not finite — using 0.8", conf)
        conf = 0.8
    clamped = min(1.0, max(0.0, conf))
    if clamped != conf:
        logger.warning("[Config] min_confidence %.3f out of range [0, 1] — clamped to %.3f", conf, clamped)
    config.min_confidence = clamped


def _validate_box_style(config: Config) -> None:
    """Clamp the detection-box line style (0 = auto for both)."""
    def _int(name: str) -> int:
        try:
            return int(getattr(config, name, 0) or 0)
        except (TypeError, ValueError):
            return 0
    config.box_line_thickness = max(0, min(10, _int('box_line_thickness')))
    for _name, _default in (('fov_line_thickness', 2), ('detect_range_line_thickness', 1),
                            ('tracer_line_thickness', 2), ('aim_marker_line_thickness', 2)):
        _v = _int(_name)
        setattr(config, _name, _default if _v <= 0 else min(10, _v))
    config.box_corner_length_pct = max(0, min(50, _int('box_corner_length_pct')))


def _validate_web_esp(config: Config) -> None:
    """web_esp_fps: the Web ESP broadcast rate cap, 15-240 Hz (the server clamps the same range)."""
    config.web_esp_fps = int(max(15, min(240, _finite(getattr(config, 'web_esp_fps', 60), 60))))


def _validate_mouse_profile(config: Config) -> None:
    """Clamp the Mouse Profile settings; the active name is sanitized (it is only ever a file name in user/mouse_profiles)."""
    from .mouse_profile import sanitize_name
    from .mouse_targets import THEMES
    c = config
    active = str(getattr(c, 'mouse_profile_active', '') or '')
    c.mouse_profile_active = sanitize_name(active) if active else ''
    theme = str(getattr(c, 'mouse_profile_theme', 'range_grid')).lower()
    c.mouse_profile_theme = theme if theme in THEMES else 'range_grid'
    c.mouse_profile_duration_s = int(max(5, min(600, _finite(getattr(c, 'mouse_profile_duration_s', 30), 30))))
    c.mouse_profile_cursor_scale = float(max(0.2, min(4.0, _finite(getattr(c, 'mouse_profile_cursor_scale', 1.0), 1.0))))
    target = str(getattr(c, 'mouse_profile_target', 'auto')).lower()
    c.mouse_profile_target = target if target in ('auto', 'local', 'web') else 'auto'
    minput = str(getattr(c, 'mouse_profile_input', 'auto')).lower()
    c.mouse_profile_input = minput if minput in ('auto', 'browser', 'makcu') else 'auto'


def _validate_data_collection(config: Config) -> None:
    """Clamp the data-collection settings; sanitize the name; an unknown format falls back to png."""
    from .data_collection import sanitize_name
    c = config
    c.data_collection_name = sanitize_name(getattr(c, 'data_collection_name', ''))
    c.data_collection_interval_ms = int(max(100, min(60000, _finite(getattr(c, 'data_collection_interval_ms', 1000), 1000))))
    c.data_collection_start_delay_s = float(max(0.0, min(60.0, _finite(getattr(c, 'data_collection_start_delay_s', 0.0), 0.0))))
    c.data_collection_change_pct = float(max(0.1, min(50.0, _finite(getattr(c, 'data_collection_change_pct', 2.0), 2.0))))
    c.data_collection_min_confidence = int(max(0, min(100, _finite(getattr(c, 'data_collection_min_confidence', 0), 0))))
    c.data_collection_jpg_quality = int(max(60, min(100, _finite(getattr(c, 'data_collection_jpg_quality', 90), 90))))
    c.data_collection_max_images = int(max(0, min(1_000_000, _finite(getattr(c, 'data_collection_max_images', 5000), 5000))))
    c.data_collection_min_free_gb = float(max(0.0, min(1000.0, _finite(getattr(c, 'data_collection_min_free_gb', 2.0), 2.0))))
    fmt = str(getattr(c, 'data_collection_format', 'png') or 'png').lower()
    c.data_collection_format = fmt if fmt in ('png', 'jpg') else 'png'


def _validate_ocr_stream(config: Config) -> None:
    """OCR1 stream: port 1-65535, and an ocr_roi_coords string that parses (else the default crop)."""
    from .roi_utils import OCR_ROI_DEFAULT, parse_roi
    config.ocr_udp_bind_port = int(max(1, min(65535, _finite(getattr(config, 'ocr_udp_bind_port', 5602), 5602))))
    if parse_roi(getattr(config, 'ocr_roi_coords', None)) is None:
        config.ocr_roi_coords = OCR_ROI_DEFAULT
    if not str(getattr(config, 'ocr_udp_bind_ip', '') or '').strip():
        config.ocr_udp_bind_ip = "0.0.0.0"


DEFAULT_ACCENT_COLOR = '#7c6cf0'
NAV_DOCKS = ('top', 'left')
UI_STYLES = ('glass', 'classic')
_HEX_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


def normalize_accent_color(value) -> str:
    """``#rrggbb`` (lower case) for a valid ``#RRGGBB``/``RRGGBB`` string, else the default accent."""
    text = str(value or '').strip()
    if re.fullmatch(r'[0-9a-fA-F]{6}', text):
        text = '#' + text
    return text.lower() if _HEX_COLOR_RE.match(text) else DEFAULT_ACCENT_COLOR


def _validate_ui_look(config: Config) -> None:
    """Repair the interface-look fields (style, accent colour, animation switch, nav dock) from outside data."""
    config.accent_color = normalize_accent_color(getattr(config, 'accent_color', DEFAULT_ACCENT_COLOR))
    config.ui_animations = bool(getattr(config, 'ui_animations', True))
    dock = str(getattr(config, 'nav_dock', 'top') or 'top').lower()
    config.nav_dock = dock if dock in NAV_DOCKS else 'top'
    style = str(getattr(config, 'ui_style', 'glass') or 'glass').strip().lower()
    config.ui_style = style if style in UI_STYLES else 'glass'


def _validate_debug_visuals(config: Config) -> None:
    """Booleans stay booleans (a stray string from a hand-edited file must not turn the HUD on) and the opacity
    is clamped to 20-100 %."""
    for attr in ('debug_visuals_enabled', 'debug_guides', 'debug_readout', 'debug_raw_vs_final',
                 'debug_labels', 'debug_timing', 'debug_legend'):
        value = getattr(config, attr, False)
        setattr(config, attr, value if isinstance(value, bool) else str(value).strip().lower() in ('1', 'true', 'yes', 'on'))
    config.debug_opacity = int(max(20, min(100, _finite(getattr(config, 'debug_opacity', 70), 70))))
    from .debug_layout import encode as _encode_layout      # unknown panels / bad numbers are dropped, 0..1 clamped
    config.debug_panel_positions = _encode_layout(getattr(config, 'debug_panel_positions', None))


def _validate_gpu_monitor(config: Config) -> None:
    """Clamp the status panel's GPU poll interval to 250-5000 ms."""
    try:
        interval = int(getattr(config, 'status_panel_gpu_interval_ms', 1000))
    except (TypeError, ValueError):
        interval = 1000
    config.status_panel_gpu_interval_ms = max(250, min(5000, interval))


def _validate_aim_math(config: Config) -> None:
    """Clamp the optional Advanced Aim Tuning fields."""
    config.aim_x_offset_frac = max(-1.0, min(1.0, float(getattr(config, 'aim_x_offset_frac', 0.0) or 0.0)))
    config.aim_y_offset_frac = max(-1.0, min(1.0, float(getattr(config, 'aim_y_offset_frac', 0.0) or 0.0)))
    config.aim_ema_smoothing = max(0.01, min(1.0, float(getattr(config, 'aim_ema_smoothing', 0.5) or 0.5)))
    config.aim_custom_snap_enabled = bool(getattr(config, 'aim_custom_snap_enabled', False))
    config.aim_custom_snap_glide_ms = int(max(0, min(1000, _finite(getattr(config, 'aim_custom_snap_glide_ms', 150), 150))))
    config.aim_custom_snap_inset_px = int(max(0, min(100, _finite(getattr(config, 'aim_custom_snap_inset_px', 0), 0))))
    config.aim_arc_enabled = bool(getattr(config, 'aim_arc_enabled', False))
    config.aim_arc_max_angle_deg = float(max(0.0, min(45.0, _finite(getattr(config, 'aim_arc_max_angle_deg', 15.0), 15.0))))
    _arc_side = str(getattr(config, 'aim_arc_side', 'random')).lower()
    config.aim_arc_side = _arc_side if _arc_side in ('random', 'left', 'right', 'alternate') else 'random'
    config.aim_arc_min_distance_px = int(max(0, min(500, _finite(getattr(config, 'aim_arc_min_distance_px', 40), 40))))
    config.prediction_velocity_deadzone_px_s = max(
        0.0, min(500.0, float(getattr(config, 'prediction_velocity_deadzone_px_s', 0.0) or 0.0)))
    config.prediction_accel_comp = int(max(0, min(100, _finite(getattr(config, 'prediction_accel_comp', 0), 0))))
    config.recoil_enabled = bool(getattr(config, 'recoil_enabled', False))
    config.recoil_without_target = bool(getattr(config, 'recoil_without_target', False))
    config.recoil_on_target = bool(getattr(config, 'recoil_on_target', True))
    config.recoil_strength = int(max(0, min(200, _finite(getattr(config, 'recoil_strength', 100), 100))))
    config.recoil_scale = float(max(0.1, min(100.0, _finite(getattr(config, 'recoil_scale', 1.0), 1.0))))


def migrate_anchor_settings(config) -> None:
    """Fold the retired Anchor Box Prediction options into their replacements (idempotent).

    * ``anchor_mode == 'linear'`` is Velocity with the Acceleration slider at 0 (the estimator only
      used the mode to zero the acceleration term), so it becomes ``velocity_accel`` + accel 0.
    * ``anchor_mode == 'disabled'`` duplicated the master switch (``anchor_enabled``): it turns the
      FOV layer off.
    """
    mode = getattr(config, 'anchor_mode', 'adaptive')
    if mode == 'linear':
        config.anchor_mode = 'velocity_accel'
        config.anchor_accel_comp = 0.0
    elif mode == 'disabled':
        config.anchor_enabled = False
        config.anchor_mode = 'adaptive'


def _validate_anchor(config: Config) -> None:
    """Clamp the Anchor Prediction settings."""
    from .anchor_prediction import MODES_UI
    migrate_anchor_settings(config)
    if getattr(config, 'anchor_mode', 'adaptive') not in MODES_UI:
        config.anchor_mode = 'adaptive'
    config.anchor_enabled = bool(getattr(config, 'anchor_enabled', False))
    config.anchor_horizon_ms = max(20.0, min(500.0, _finite(getattr(config, 'anchor_horizon_ms', 100.0), 100.0)))
    config.anchor_strength = max(0.0, min(1.5, _finite(getattr(config, 'anchor_strength', 1.0), 1.0)))
    config.anchor_velocity_smoothing = max(
        0.0, min(1.0, _finite(getattr(config, 'anchor_velocity_smoothing', 0.4), 0.4)))
    config.anchor_accel_comp = max(0.0, min(1.0, _finite(getattr(config, 'anchor_accel_comp', 0.35), 0.35)))
    config.anchor_confidence_threshold = max(
        0.0, min(1.0, _finite(getattr(config, 'anchor_confidence_threshold', 0.35), 0.35)))
    config.anchor_history_len = int(max(4, min(12, _finite(getattr(config, 'anchor_history_len', 6), 6))))
    config.anchor_max_distance_pct = max(
        0.0, min(100.0, _finite(getattr(config, 'anchor_max_distance_pct', 25.0), 25.0)))
    config.anchor_fov_influence_adaptive = max(
        0.0, min(1.0, _finite(getattr(config, 'anchor_fov_influence_adaptive', 0.5), 0.5)))
    config.anchor_fov_influence_dynamic = max(
        0.0, min(1.0, _finite(getattr(config, 'anchor_fov_influence_dynamic', 0.5), 0.5)))


def _validate_anchor_fov(config: Config) -> None:
    """Clamp the Anchor FOV settings (core/anchor_fov.py)."""
    from .anchor_fov import SOURCES, POSITIONS, LOST_MODES, RADIUS_MODES

    def pick(name, allowed, default):
        if getattr(config, name, default) not in allowed:
            setattr(config, name, default)

    def num(name, default, lo, hi, cast=float):
        setattr(config, name, cast(max(lo, min(hi, _finite(getattr(config, name, default), default)))))

    pick('afov_source', SOURCES, 'detection')
    pick('afov_position', POSITIONS, 'center')
    pick('afov_lost_behavior', LOST_MODES, 'hold')
    pick('afov_radius_mode', RADIUS_MODES, 'distance')
    num('afov_offset_x', 0, -1000, 1000, int)
    num('afov_offset_y', 0, -1000, 1000, int)
    num('afov_follow_speed', 12.0, 0.5, 100.0)
    config.afov_smart_tracking = bool(getattr(config, 'afov_smart_tracking', False))
    num('afov_search_radius_pct', 150, 100, 400, int)
    num('afov_shrink_start', 0.10, 0.0, 2.0)
    num('afov_expand_end', 0.80, 0.05, 2.0)
    if config.afov_expand_end < config.afov_shrink_start + 0.05:      # the curve needs a span to widen over
        config.afov_expand_end = min(2.0, config.afov_shrink_start + 0.05)


def _finite(value, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _validate_tracking(config: Config) -> None:
    """Clamp the FOV-shrink-mode and target-tracking fields."""
    if getattr(config, 'fov_shrink_mode', 'adaptive') not in ('fixed', 'adaptive', 'dynamic', 'anchor'):
        config.fov_shrink_mode = 'adaptive'
    # FOV bounds: a zero/negative/NaN extent or a 0% shrink floor would make the
    # filter reject everything or the shrink controller degenerate.
    config.fov_size = int(max(1, min(8192, _finite(getattr(config, 'fov_size', 200), 200))))
    config.fov_height = int(max(1, min(8192, _finite(getattr(config, 'fov_height', config.fov_size), config.fov_size))))
    config.fov_min_size_pct = float(max(1.0, min(100.0, _finite(getattr(config, 'fov_min_size_pct', 50.0), 50.0))))
    config.fov_min_size_duration = float(max(0.0, min(30.0, _finite(getattr(config, 'fov_min_size_duration', 1.0), 1.0))))
    config.fov_dynamic_safeguards = bool(getattr(config, 'fov_dynamic_safeguards', False))
    if getattr(config, 'fov_radius_mode', 'fixed') not in ('fixed', 'distance'):
        config.fov_radius_mode = 'fixed'
    config.fov_shrink_start = float(max(0.0, min(2.0, _finite(getattr(config, 'fov_shrink_start', 0.10), 0.10))))
    config.fov_expand_end = float(max(0.05, min(2.0, _finite(getattr(config, 'fov_expand_end', 0.80), 0.80))))
    if config.fov_expand_end < config.fov_shrink_start + 0.05:       # the curve needs a span to widen over
        config.fov_expand_end = min(2.0, config.fov_shrink_start + 0.05)
    config.fov_retention_enabled = bool(getattr(config, 'fov_retention_enabled', False))
    config.fov_retention_pct = float(max(100.0, min(400.0, _finite(getattr(config, 'fov_retention_pct', 100.0), 100.0))))
    config.fov_expand_delay_ms = int(max(0, min(5000, _finite(getattr(config, 'fov_expand_delay_ms', 200), 200))))
    config.fov_recovery_duration_ms = int(max(0, min(5000, _finite(getattr(config, 'fov_recovery_duration_ms', 400), 400))))
    config.lock_persistence_ms = int(max(0, min(5000, _finite(getattr(config, 'lock_persistence_ms', 250), 250))))
    config.lost_target_timeout_ms = int(max(0, min(10000, _finite(getattr(config, 'lost_target_timeout_ms', 1500), 1500))))
    config.min_lock_duration_ms = int(max(0, min(5000, _finite(getattr(config, 'min_lock_duration_ms', 150), 150))))
    config.target_switch_threshold = max(0.0, min(1.0, _finite(getattr(config, 'target_switch_threshold', 0.35), 0.35)))
    config.reacquire_radius_px = int(max(0, min(1000, _finite(getattr(config, 'reacquire_radius_px', 150), 150))))
    config.proximity_enabled = bool(getattr(config, 'proximity_enabled', False))
    config.proximity_strength = int(max(0, min(100, _finite(getattr(config, 'proximity_strength', 50), 50))))
    config.proximity_compete_pct = int(max(100, min(300, _finite(getattr(config, 'proximity_compete_pct', 150), 150))))
    config.proximity_dwell_ms = int(max(40, min(500, _finite(getattr(config, 'proximity_dwell_ms', 120), 120))))
    # 0 = "same as min_confidence"; otherwise it can't exceed it (a lock-keeping
    # bar higher than the acquisition bar would drop locks you just made).
    tc = max(0.0, min(1.0, _finite(getattr(config, 'tracking_confidence', 0.0), 0.0)))
    mc = _finite(getattr(config, 'min_confidence', 0.8), 0.8)
    config.tracking_confidence = 0.0 if tc <= 0.0 else min(tc, mc)


def _validate_mouse_method(config: Config) -> None:
    """驗證並修正滑鼠移動方式"""
    # 驗證滑鼠移動方式是否為有效值
    valid_move_methods = ('mouse_event', 'sendinput', 'ddxoft', 'arduino', 'makcu', 'xbox', 'vigem_network')
    if config.mouse_move_method not in valid_move_methods:
        config.mouse_move_method = 'mouse_event'

    # 驗證滑鼠點擊方式是否為有效值
    valid_click_methods = ('mouse_event', 'sendinput', 'ddxoft', 'arduino', 'makcu', 'xbox', 'vigem_network')
    if config.mouse_click_method not in valid_click_methods:
        config.mouse_click_method = 'mouse_event'

    if getattr(config, 'makcu_aim_button', 'lmb') not in ('lmb', 'rmb', 'mmb', 'off'):
        config.makcu_aim_button = 'lmb'
    if getattr(config, 'makcu_always_aim_button', 'off') not in ('off', 'lmb', 'rmb', 'mmb', 'side1', 'side2'):
        config.makcu_always_aim_button = 'off'
    for _attr, _default in (('vigem_net_input_deadzone', 0.02), ('vigem_net_game_deadzone', 0.0)):
        try:
            _v = float(getattr(config, _attr, _default))
        except (TypeError, ValueError):
            _v = _default
        setattr(config, _attr, max(0.0, min(0.5, _v)) if _v == _v else _default)
    try:
        _rel = int(getattr(config, 'vigem_net_release_ms', 50))
    except (TypeError, ValueError):
        _rel = 50
    config.vigem_net_release_ms = max(10, min(500, _rel))
    if getattr(config, 'remote_aim_button', 'rmb') not in ('off', 'lmb', 'rmb', 'mmb', 'side1', 'side2'):
        config.remote_aim_button = 'rmb'
    if getattr(config, 'makcu_connection', 'serial') not in ('serial', 'udp'):
        config.makcu_connection = 'serial'
    try:
        port = int(getattr(config, 'makcu_udp_port', 8080))
    except (TypeError, ValueError):
        port = 8080
    config.makcu_udp_port = port if 1 <= port <= 65535 else 8080
    try:
        spread = int(getattr(config, 'makcu_mouse_spread', 0))
    except (TypeError, ValueError):
        spread = 0
    config.makcu_mouse_spread = max(0, min(100, spread))


def _validate_screenshot_method(config: Config) -> None:
    """驗證並修正螢幕截圖方式"""
    valid_screenshot_methods = ('mss', 'dxcam', 'uvc', 'ndi', 'udp')
    if getattr(config, 'screenshot_method', 'mss') not in valid_screenshot_methods:
        config.screenshot_method = 'mss'
    # Legacy migration: 'ffmpeg' used to be its own top-level capture_method
    # value. It was always DirectShow under the hood (ffmpeg's Windows
    # capture input has no MSMF demuxer) — fold it into the new
    # dshow + v1 + ffmpeg_enabled shape instead of a bare 4th method.
    if getattr(config, 'uvc_capture_method', 'msmf') == 'ffmpeg':
        config.uvc_capture_method = 'dshow'
        config.uvc_dshow_backend = 'v1'
        config.uvc_ffmpeg_enabled = True
    if getattr(config, 'uvc_capture_method', 'msmf') not in ('dshow', 'msmf', 'any'):
        config.uvc_capture_method = 'msmf'
    if getattr(config, 'uvc_dshow_backend', 'v1') not in ('v1', 'v2'):
        config.uvc_dshow_backend = 'v1'
    config.uvc_ffmpeg_enabled = bool(getattr(config, 'uvc_ffmpeg_enabled', False))
    if getattr(config, 'uvc_video_format', 'mjpeg') not in ('mjpeg', 'yuy2', 'nv12', 'yuv420p'):
        config.uvc_video_format = 'mjpeg'
    if getattr(config, 'uvc_crop_mode', 'dynamic') not in ('dynamic', 'fixed'):
        config.uvc_crop_mode = 'dynamic'
    config.ndi_source_name = str(getattr(config, 'ndi_source_name', '') or '').strip()


def _validate_detect_range_size(config: Config) -> None:
    """驗證並修正 AI 偵測範圍（正方形邊長）

    規則：
    - 最小不得小於 max(fov_size, fov_height) — the square detection region
      must be able to contain the full FOV rectangle, not just its width
    - 最大不得大於螢幕高度
    """
    try:
        raw = int(getattr(config, 'detect_range_size', config.height))
    except (TypeError, ValueError):
        raw = int(config.height)

    fov_w = int(getattr(config, 'fov_size', 0) or 0)
    fov_h = int(getattr(config, 'fov_height', 0) or 0)
    min_size = max(fov_w, fov_h)
    max_size = int(getattr(config, 'height', raw) or raw)
    if max_size <= 0:
        max_size = raw if raw > 0 else 1
    # fov_size is itself user-configured and isn't validated against the
    # screen height anywhere else, so a config with fov_size > height would
    # otherwise make min_size > max_size below — max(min_size, min(max_size,
    # raw)) then evaluates to min_size, violating the documented "must not
    # be larger than screen height" invariant. Clamp the lower bound to the
    # upper bound first so that can't happen.
    min_size = min(min_size, max_size)

    clamped = max(min_size, min(max_size, raw))
    config.detect_range_size = clamped


def _validate_inference_backend(config: Config) -> None:
    """驗證並修正推理後端選擇"""
    valid_backends = ("auto", "tensorrt", "cuda", "directml", "cpu")
    if getattr(config, "inference_backend", "auto") not in valid_backends:
        config.inference_backend = "auto"


def _validate_switch_interval(config: Config) -> None:
    from .perf_tuning import normalize_switch_interval_ms
    config.switch_interval_ms = normalize_switch_interval_ms(getattr(config, "switch_interval_ms", 0))


def _validate_thread_priority(config: Config) -> None:
    valid = ("normal", "above_normal", "high", "time_critical")
    if getattr(config, "thread_priority", "high") not in valid:
        config.thread_priority = "high"
