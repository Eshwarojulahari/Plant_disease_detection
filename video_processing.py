import cv2

def extract_frames(video_path, frame_interval=5):
    """
    Extract frames from video at a given interval
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_interval == 0:
            frames.append(frame)

        frame_id += 1

    cap.release()
    return frames
