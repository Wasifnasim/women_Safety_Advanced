"""
analytics.py
------------
Pure Python logic — no ML, no training.
Checks spatial + temporal conditions to raise alerts.
"""

import math
from datetime import datetime
from collections import deque


# ── Tuneable thresholds ────────────────────────────────────────────────────────
SURROUND_RADIUS_PX    = 250   # pixel distance to consider "nearby"
SURROUND_MIN_MEN      = 2     # how many men trigger the "surrounded" alert
NIGHT_START_HOUR      = 20    # 8 PM
NIGHT_END_HOUR        = 6     # 6 AM

# Snatch / sudden-approach detection
SNATCH_VERY_CLOSE_PX  = 200   # immediate alert if any person pair this close
SNATCH_APPROACH_PX    = 60    # how much closer attacker must get in window
SNATCH_WINDOW_FRAMES  = 8     # sliding window to measure approach speed

# Per-person approach tracking: {pair_key -> deque of distances}
_approach_history: dict = {}


def _is_night():
    h = datetime.now().hour
    return h >= NIGHT_START_HOUR or h < NIGHT_END_HOUR


def _distance(p1, p2):
    return math.hypot(p1["cx"] - p2["cx"], p1["cy"] - p2["cy"])


def _pair_key(p1, p2):
    """Stable key for a pair based on their rounded position."""
    return (round(p1["cx"] / 60), round(p1["cy"] / 60),
            round(p2["cx"] / 60), round(p2["cy"] / 60))


def check_anomalies(women, men, camera_id="CAM-01"):
    """
    Given lists of detected women and men (each a dict with cx, cy, bbox),
    return a list of alert dicts.
    """
    alerts = []
    night = _is_night()
    alert_types_fired = set()   # deduplicate within one frame

    # ── 1. Lone woman at night ─────────────────────────────────────────────────
    if night and len(women) == 1 and len(men) == 0:
        alerts.append({
            "type":     "lone_woman_night",
            "severity": "medium",
            "camera":   camera_id,
            "message":  "Lone woman detected at night",
            "color":    (0, 165, 255),
        })
        alert_types_fired.add("lone_woman_night")

    # ── 2. Woman surrounded by men ─────────────────────────────────────────────
    for w in women:
        nearby = [m for m in men if _distance(w, m) < SURROUND_RADIUS_PX]
        if len(nearby) >= SURROUND_MIN_MEN and "surrounded" not in alert_types_fired:
            alerts.append({
                "type":     "surrounded",
                "severity": "high",
                "camera":   camera_id,
                "message":  f"Woman surrounded by {len(nearby)} men!",
                "color":    (0, 0, 220),
            })
            alert_types_fired.add("surrounded")

    # ── 3. Sudden approach / snatch detection ─────────────────────────────────
    # Works with ANY two detected people — gender-agnostic.
    # Case A: Immediate alert if two persons are EXTREMELY close
    all_persons = women + men
    for i, p1 in enumerate(all_persons):
        for p2 in all_persons[i+1:]:
            dist = _distance(p1, p2)
            if dist < SNATCH_VERY_CLOSE_PX and "snatch" not in alert_types_fired:
                # Track whether they're converging
                key = _pair_key(p1, p2)
                if key not in _approach_history:
                    _approach_history[key] = deque(maxlen=SNATCH_WINDOW_FRAMES)
                _approach_history[key].append(dist)

                hist = _approach_history[key]
                if len(hist) >= 3:
                    # If they've been getting closer consistently
                    approach_delta = hist[0] - hist[-1]
                    if approach_delta > SNATCH_APPROACH_PX:
                        alerts.append({
                            "type":     "surrounded",    # reuses popup logic
                            "severity": "high",
                            "camera":   camera_id,
                            "message":  "⚠️ Sudden approach detected — possible assault / theft!",
                            "color":    (0, 0, 255),
                        })
                        alert_types_fired.add("snatch")
                        _approach_history[key].clear()

    # Case B: Even if no history yet, two persons very very close = immediate flag
    if "snatch" not in alert_types_fired and "surrounded" not in alert_types_fired:
        for i, p1 in enumerate(all_persons):
            for p2 in all_persons[i+1:]:
                dist = _distance(p1, p2)
                if dist < 120:    # extremely close — fire immediately
                    alerts.append({
                        "type":     "surrounded",
                        "severity": "high",
                        "camera":   camera_id,
                        "message":  "⚠️ Physical confrontation detected — persons dangerously close!",
                        "color":    (0, 0, 255),
                    })
                    alert_types_fired.add("snatch")
                    break
            if "snatch" in alert_types_fired:
                break

    # ── 4. High male-to-female ratio at night ──────────────────────────────────
    if night and len(women) > 0:
        ratio = len(men) / len(women)
        if ratio >= 5:
            alerts.append({
                "type":     "high_ratio",
                "severity": "medium",
                "camera":   camera_id,
                "message":  f"High M:F ratio ({len(men)}:{len(women)}) at night",
                "color":    (0, 165, 255),
            })

    # ── 5. Women alone at night ────────────────────────────────────────────────
    if night and len(women) > 1 and len(men) == 0:
        alerts.append({
            "type":     "women_alone_night",
            "severity": "low",
            "camera":   camera_id,
            "message":  f"{len(women)} women present with no men at night",
            "color":    (0, 215, 255),
        })

    return alerts
