import cv2

def test_cameras():
    print("Testing camera indices 0 to 10...")
    available_cams = []
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(i)
            
        if cap is not None and cap.isOpened():
            print(f"Camera index {i} is AVAILABLE.")
            available_cams.append(i)
            cap.release()
        else:
            print(f"Camera index {i} is NOT available.")
            
    print(f"\nAvailable camera indices: {available_cams}")

if __name__ == "__main__":
    test_cameras()
