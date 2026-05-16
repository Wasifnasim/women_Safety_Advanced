import cv2, sys, math
sys.path.insert(0, r'c:\Users\furqa\Desktop\women_safety_prototype')
from detector import process_frame_video_demo
from analytics import check_anomalies

cap = cv2.VideoCapture(r'c:\Users\furqa\Desktop\women_safety_prototype\video\grok-video-5cf8ef17-c72f-4bce-8e63-161cd60425d4.mp4')
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames: {total}")

alert_frames = []

for fno in range(0, total, 5):   # every 5th frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
    ret, frame = cap.read()
    if not ret:
        break
    _, women, men, all_p = process_frame_video_demo(frame)
    alerts = check_anomalies(women, men, "CAM-DEMO")
    if alerts:
        msg = alerts[0]["message"]
        print(f"Frame {fno:3d}: ALERT -> {msg}  (women={len(women)} men={len(men)})")
        alert_frames.append(fno)
    else:
        if women or men:
            dists = []
            for w in women:
                for m in men:
                    dists.append(round(math.hypot(w['cx']-m['cx'], w['cy']-m['cy']), 1))
            print(f"Frame {fno:3d}: No alert  women={len(women)} men={len(men)}  dists={dists}")

cap.release()
print(f"\nAlert fired on {len(alert_frames)} frames: {alert_frames[:10]}")
