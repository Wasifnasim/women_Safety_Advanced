"""
app.py  —  Women Safety Analytics Prototype
--------------------------------------------
Run with:   streamlit run app.py

All models are PRE-TRAINED — nothing to train.
  YOLOv8n.pt  downloads automatically (~6 MB)  on first run
  DeepFace    downloads automatically (~500 MB) on first run
  MediaPipe   downloads automatically (~25 MB)  on first run
"""

import time
import cv2
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

from detector     import process_frame, process_frame_video_demo
from analytics    import check_anomalies
from sos_detector import detect_sos
from database     import init_db, log_alert, get_recent_alerts, get_hourly_counts, clear_all

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Women Safety Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Init DB ───────────────────────────────────────────────────────────────────
init_db()

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .alert-high   { background:#fff0f0; border-left:4px solid #e53e3e;
                    padding:10px 14px; border-radius:6px; margin:6px 0; }
    .alert-medium { background:#fffbeb; border-left:4px solid #d69e2e;
                    padding:10px 14px; border-radius:6px; margin:6px 0; }
    .alert-low    { background:#f0fff4; border-left:4px solid #38a169;
                    padding:10px 14px; border-radius:6px; margin:6px 0; }
    .alert-title  { font-weight:600; font-size:13px; margin:0 0 2px 0; }
    .alert-meta   { font-size:11px; color:#666; margin:0; }
    .stat-box     { text-align:center; padding:16px; border-radius:8px;
                    background:#f8f9fa; }

    /* ── Danger popup banner ── */
    @keyframes pulse-border {
        0%   { box-shadow: 0 0 0 0 rgba(229,62,62,0.7); }
        70%  { box-shadow: 0 0 0 16px rgba(229,62,62,0); }
        100% { box-shadow: 0 0 0 0  rgba(229,62,62,0); }
    }
    .danger-popup {
        position: fixed;
        top: 60px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 9999;
        background: linear-gradient(135deg, #c0392b, #e74c3c);
        color: #fff;
        padding: 18px 36px;
        border-radius: 14px;
        font-size: 20px;
        font-weight: 700;
        letter-spacing: 0.5px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        animation: pulse-border 1.2s infinite;
        text-align: center;
        min-width: 380px;
    }
    .danger-popup .popup-icon { font-size: 28px; display:block; margin-bottom:4px; }
    .danger-popup .popup-sub  { font-size: 13px; font-weight:400; opacity:0.88; margin-top:4px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    VIDEO_FILE = "video/grok-video-5cf8ef17-c72f-4bce-8e63-161cd60425d4.mp4"

    video_source = st.selectbox(
        "Video source",
        ["Webcam (0)", "Webcam (1)", "Webcam (2)", "Webcam (3)",
         "🎬 Demo video (purse snatch)", "Demo mode (no camera)"],
        index=0,
    )

    show_skeleton = st.toggle("Show pose skeleton (SOS)", value=True)
    enable_sos    = st.toggle("Enable SOS detection", value=True)
    confidence_th = st.slider("Detection confidence", 0.3, 0.9, 0.45, 0.05)

    st.divider()
    camera_id = st.text_input("Camera ID label", value="CAM-01")

    st.divider()
    if st.button("🗑️ Clear alert history"):
        clear_all()
        st.success("Cleared!")

    st.divider()
    st.caption("Women Safety Analytics v1.0")
    st.caption("Pre-trained models: YOLOv8 · DeepFace · MediaPipe")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛡️ Women Safety Analytics")
st.caption(f"Live monitoring · {datetime.now().strftime('%A, %d %B %Y')}")

# ── Metric placeholders (top row) ─────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
ph_total  = m1.empty()
ph_women  = m2.empty()
ph_men    = m3.empty()
ph_alerts = m4.empty()
ph_status = m5.empty()

# ── Main layout ───────────────────────────────────────────────────────────────
col_feed, col_alerts = st.columns([3, 2])

with col_feed:
    st.subheader("📹 Live Camera Feed")
    feed_ph = st.empty()

with col_alerts:
    st.subheader("🚨 Active Alerts")
    alert_ph = st.empty()

# ── Bottom row ────────────────────────────────────────────────────────────────
col_chart, col_log = st.columns(2)

with col_chart:
    st.subheader("📊 Alert Frequency")
    chart_ph = st.empty()

with col_log:
    st.subheader("📋 Alert Log")
    log_ph = st.empty()


# ── Session state ─────────────────────────────────────────────────────────────
if "last_alert_msg" not in st.session_state:
    st.session_state.last_alert_msg = ""

# Placeholder at the very top for the danger popup
popup_ph = st.empty()


def render_alerts(active_alerts):
    if not active_alerts:
        alert_ph.info("No active alerts — scene is safe.")
        return

    html = ""
    for a in active_alerts:
        cls = f"alert-{a['severity']}"
        icon = "🔴" if a["severity"] == "high" else "🟡" if a["severity"] == "medium" else "🟢"
        html += f"""
        <div class="{cls}">
          <p class="alert-title">{icon} {a['message']}</p>
          <p class="alert-meta">{a['camera']} · {datetime.now().strftime('%H:%M:%S')}</p>
        </div>"""
    alert_ph.markdown(html, unsafe_allow_html=True)


# ── Helper: danger popup + toast ──────────────────────────────────────────────
def render_popup(active_alerts):
    """Show a fixed-position danger popup when a 'surrounded' alert fires."""
    high = [a for a in active_alerts if a.get("severity") == "high" and a.get("type") == "surrounded"]
    if high:
        msg = high[0]["message"]
        popup_ph.markdown(
            f'<div class="danger-popup">'
            f'<span class="popup-icon">🚨 DANGER ALERT</span>'
            f'{msg}'
            f'<div class="popup-sub">{high[0]["camera"]} · Real-time detection</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Fire st.toast only once per unique alert message
        if st.session_state.last_alert_msg != msg:
            st.toast(f"🚨 ALERT: {msg}", icon="🔴")
            st.session_state.last_alert_msg = msg
    else:
        popup_ph.empty()
        st.session_state.last_alert_msg = ""


# ── Helper: render metrics ─────────────────────────────────────────────────────
def render_metrics(total, women_c, men_c, alert_count, sos_active):
    ph_total.metric("👥 Total persons",  total)
    ph_women.metric("👩 Women",          women_c, delta=None)
    ph_men.metric(  "👨 Men",            men_c,   delta=None)
    ph_alerts.metric("🚨 Alerts today",  alert_count)
    ph_status.metric("🆘 SOS",  "ACTIVE" if sos_active else "Clear")


# ── Helper: render chart ───────────────────────────────────────────────────────
def render_chart():
    df = get_hourly_counts()
    if df.empty:
        chart_ph.info("No alert data yet.")
        return
    fig = px.bar(
        df, x="hour", y="count", color="alert_type",
        labels={"hour": "Hour of day", "count": "Alerts", "alert_type": "Type"},
        height=220,
        color_discrete_map={
            "surrounded":       "#e53e3e",
            "lone_woman_night": "#d69e2e",
            "high_ratio":       "#805ad5",
            "sos":              "#3182ce",
        }
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=True)
    chart_ph.plotly_chart(fig, key=f"chart_{int(time.time()*1000)}")


# ── Helper: render log table ───────────────────────────────────────────────────
def render_log():
    df = get_recent_alerts(15)
    if df.empty:
        log_ph.info("No alerts logged yet.")
        return
    df = df[["timestamp", "alert_type", "severity", "camera", "message"]]
    df.columns = ["Time", "Type", "Severity", "Camera", "Message"]
    log_ph.dataframe(df, width="stretch", hide_index=True)


# ── Demo mode: synthetic frame ────────────────────────────────────────────────
def make_demo_frame():
    """Create a fake annotated frame for demo when no camera is available."""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)

    cv2.putText(frame, "DEMO MODE — No Camera Connected",
                (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
    cv2.putText(frame, "Connect a webcam and select Webcam (0)",
                (80, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1)

    # Draw fake bounding boxes to show what it looks like
    cv2.rectangle(frame, (80,  150), (170, 380), (0, 210, 110), 2)
    cv2.putText(frame, "Woman 91%", (83, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,210,110), 1)
    cv2.rectangle(frame, (200, 140), (290, 380), (220, 100, 30), 2)
    cv2.putText(frame, "Man  88%",  (203, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,100,30), 1)
    cv2.rectangle(frame, (330, 155), (420, 375), (220, 100, 30), 2)
    cv2.putText(frame, "Man  76%",  (333, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,100,30), 1)
    cv2.rectangle(frame, (460, 148), (550, 370), (220, 100, 30), 2)
    cv2.putText(frame, "Man  82%",  (463, 143), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,100,30), 1)

    # Alert overlay
    cv2.rectangle(frame, (0, 0), (640, 30), (0, 0, 180), -1)
    cv2.putText(frame, "ALERT: Woman surrounded by 3 men",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return frame


# ── Main loop ─────────────────────────────────────────────────────────────────
import re, os
DEMO_MODE  = video_source == "Demo mode (no camera)"
VIDEO_MODE = video_source == "🎬 Demo video (purse snatch)"

match = re.search(r'\((\d+)\)', video_source)
cam_index = int(match.group(1)) if match else 0

cap = None

if VIDEO_MODE:
    # Open the demo video file (loop by rewinding when EOF)
    vpath = os.path.join(os.path.dirname(__file__), VIDEO_FILE)
    if "video_cap" not in st.session_state or st.session_state.get("video_path") != vpath:
        if "video_cap" in st.session_state and st.session_state.video_cap is not None:
            st.session_state.video_cap.release()
        vc = cv2.VideoCapture(vpath)
        st.session_state.video_cap  = vc
        st.session_state.video_path = vpath
    cap = st.session_state.video_cap
    if not cap.isOpened():
        st.error(f"Could not open video: {vpath}")
        st.stop()

elif not DEMO_MODE:
    # Release video cap if we were in video mode before
    if "video_cap" in st.session_state and st.session_state.video_cap is not None:
        st.session_state.video_cap.release()
        st.session_state.video_cap = None

    if "camera" in st.session_state and st.session_state.camera is not None:
        if st.session_state.get('last_cam_index') != cam_index:
            st.session_state.camera.release()
            st.session_state.camera = None

    st.session_state.last_cam_index = cam_index

    if "camera" not in st.session_state or st.session_state.camera is None:
        c = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not c.isOpened():
            c = cv2.VideoCapture(cam_index)
        st.session_state.camera = c

    cap = st.session_state.camera
    if not cap.isOpened():
        st.warning("⚠️ Camera not found — switching to demo mode automatically.")
        DEMO_MODE = True

total_alerts = 0
last_chart_update = 0

STOP = st.button("⏹ Stop")

while not STOP:

    # ── Grab frame ────────────────────────────────────────────────────────────
    sos_active = False

    if DEMO_MODE:
        frame = make_demo_frame()
        import numpy as np
        women_list = [{"bbox": (80,150,170,380),  "cx":125, "cy":265}]
        men_list   = [{"bbox": (200,140,290,380), "cx":245, "cy":260},
                      {"bbox": (330,155,420,375), "cx":375, "cy":265},
                      {"bbox": (460,148,550,370), "cx":505, "cy":259}]
        time.sleep(0.5)

    elif VIDEO_MODE:
        ret, frame = cap.read()
        if not ret:
            # Loop: rewind video to start
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret:
            st.error("Could not read demo video.")
            break

        # Use the gender-agnostic demo detector
        frame, women_list, men_list, _ = process_frame_video_demo(frame)

        # SOS detection on video too
        if enable_sos:
            sos_active, frame = detect_sos(frame)
            if sos_active:
                cv2.putText(frame, "SOS GESTURE DETECTED!",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    else:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera read failed.")
            break

        # ── Run YOLO + DeepFace ───────────────────────────────────────────────
        frame, women_list, men_list = process_frame(frame)

        # ── Run SOS detection ─────────────────────────────────────────────────
        if enable_sos:
            sos_active, frame = detect_sos(frame)
            if sos_active:
                cv2.putText(frame, "SOS GESTURE DETECTED!",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # ── Check anomalies ───────────────────────────────────────────────────────
    active_alerts = check_anomalies(women_list, men_list, camera_id)
    if DEMO_MODE:
        # Inject a demo surrounded alert always in demo mode
        active_alerts = [{
            "type": "surrounded", "severity": "high",
            "camera": camera_id, "message": "Woman surrounded by 3 men (demo)"
        }]
        sos_active = False

    # Log new alerts to DB
    for a in active_alerts:
        log_alert(a)
        total_alerts += 1

    # ── Draw alert overlay on frame ───────────────────────────────────────────
    if active_alerts and not DEMO_MODE:
        msg = active_alerts[0]["message"]
        col = (0, 0, 200) if active_alerts[0]["severity"] == "high" else (0, 140, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), col, -1)
        cv2.putText(frame, f"ALERT: {msg}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # ── Draw gender count on frame ────────────────────────────────────────────
    if not DEMO_MODE:
        wc, mc = len(women_list), len(men_list)
        cv2.putText(frame, f"Women:{wc}  Men:{mc}",
                    (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # ── Update UI ─────────────────────────────────────────────────────────────
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    feed_ph.image(rgb, channels="RGB", width="stretch")

    render_metrics(
        len(women_list) + len(men_list),
        len(women_list), len(men_list),
        total_alerts,
        sos_active
    )
    render_alerts(active_alerts)
    render_popup(active_alerts)

    # Update chart + log every 5 seconds to avoid lag
    now = time.time()
    if now - last_chart_update > 5:
        render_chart()
        render_log()
        last_chart_update = now

# ── Cleanup ────────────────────────────────────────────────────────────────────
if cap and cap.isOpened():
    cap.release()

st.success("Monitoring stopped.")
