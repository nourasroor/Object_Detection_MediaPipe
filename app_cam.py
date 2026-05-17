import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time

MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 5
FONT_THICKNESS = 3
TEXT_COLOR = (255, 0, 0)  # re
CAM_INDEX = 0
FRAME_COUNT = 0
#Drawing boumding 
def visualize(
    image,
    detection_result
) -> np.ndarray:
  """Draws bounding boxes on the input image and return it.
  Args:
    image: The input RGB image.
    detection_result: The list of all "Detection" entities to be visualize.
  Returns:
    Image with bounding boxes.
  """
  for detection in detection_result.detections:
    # Draw bounding_box
    bbox = detection.bounding_box
    start_point = bbox.origin_x, bbox.origin_y
    end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
    cv2.rectangle(image, start_point, end_point, TEXT_COLOR, 3)

    # Draw label and score
    category = detection.categories[0]
    category_name = category.category_name
    probability = round(category.score, 2)
    result_text = category_name + ' (' + str(probability) + ')'
    text_location = (MARGIN + bbox.origin_x,
                     MARGIN + ROW_SIZE + bbox.origin_y)
    cv2.putText(image, result_text, text_location, cv2.FONT_HERSHEY_PLAIN,
                FONT_SIZE, TEXT_COLOR, FONT_THICKNESS)

  return image

# Object Detection Setup

model_path = (r'D:\Route_AI\Sessions_DL\MediaPipe_PROJECT\Models\efficientdet_lite0.tflite')

print('Loading Model......')
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.5)
detector = vision.ObjectDetector.create_from_options(options)
print('Model Loaded Successfully!')

#Open camera and start detection
print('Starting Camera')
capture = cv2.VideoCapture(CAM_INDEX)
time.sleep(1)

if not capture.isOpened():
   print('Error: could not open camera')
   exit()

capture.set(cv2.CAP_PROP_FRAME_WIDTH,800)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT,700)


print('Camera warmup')
for i in range(10):
   capture.read()
   time.sleep(0.1)

print("Camera Ready NOW....")

while True:
    ret , frame = capture.read()

    if not ret or frame is None:
        print('Unable to read from camera. Exiting..')
        continue

    FRAME_COUNT +=1
    print(f'Processing frame {FRAME_COUNT}....')

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_frame =  mp.Image(image_format=mp.ImageFormat.SRGB, data= rgb_frame)
    detection_result = detector.detect(mp_frame)
    annotated_frame = visualize(rgb_frame.copy(), detection_result)
    displayed_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
    
    cv2.putText(displayed_frame , "Press 'q' to quit ", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1 , (0,255,0), 2)
    cv2.putText(displayed_frame , f"Frame: {FRAME_COUNT} ", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1 , (0,255,0), 2)

    
    cv2.imshow('MediaPipe Object Detection',displayed_frame)


    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
       print('Exiting...')
       break

capture.release()
cv2.destroyAllWindows()
detector.close()
print("Camera released and windows closed.....Goodby!")