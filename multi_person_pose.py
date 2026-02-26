import cv2
import math
import numpy as np
import urllib.request
import os

# MediaPipe new Tasks API imports
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def download_model(model_path):
    print("Downloading model...")
    url = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task'
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded.")

def main():
    model_path = 'pose_landmarker_heavy.task'
    if not os.path.exists(model_path):
        download_model(model_path)
        
    base_options = python.BaseOptions(model_asset_path=model_path)
    
    # Configure PoseLandmarker for multiple poses
    # num_poses is how we configure it to detect multiple people
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=5 # Support up to 5 people simultaneously
    )
    
    detector = vision.PoseLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect poses
        detection_result = detector.detect(mp_image)
        
        annotated_image = rgb_frame.copy()
        
        # Check if we got any poses
        if detection_result.pose_landmarks:
            for pose_landmarks in detection_result.pose_landmarks:
                # Need to convert landmarks to the format expected by drawing_utils
                from mediapipe.framework.formats import landmark_pb2
                
                pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                pose_landmarks_proto.landmark.extend([
                    landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
                ])
                
                # Draw the pose landmarks
                mp.solutions.drawing_utils.draw_landmarks(
                    annotated_image,
                    pose_landmarks_proto,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    mp.solutions.drawing_styles.get_default_pose_landmarks_style()
                )
                
        # Convert back to BGR for display
        bgr_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        
        cv2.imshow("Multi-Person MediaPipe Pose", bgr_image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

if __name__ == "__main__":
    main()
