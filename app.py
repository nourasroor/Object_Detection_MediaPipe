import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import streamlit as st


st.set_page_config(page_title='MediaPipe Object Detection',
                    page_icon=':guardsman:')

st.title('MediaPipe Object Detection')
st.write('This demo uses MediaPipe Object Detection to detect objects in an image.' \
         'You can upload your own image or use the default one provided below')

uploaded_file = st.file_uploader('Upload an image',type=['jpg','jpeg','png'])

MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (255, 0, 0)  # re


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


model_path = (r'D:\Route_AI\Sessions_DL\MediaPipe_PROJECT\Models\efficientdet_lite0.tflite')

#Create an ObjectDetector object.
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.ObjectDetectorOptions(base_options=base_options, score_threshold=0.5)
detector = vision.ObjectDetector.create_from_options(options)


if uploaded_file is not None:
  
    #uploaded_file --> RAW Bytes array --> covert to np.arr --> decode rgb

    file_bytes = np.asarray(bytearray(uploaded_file.read()),dtype=np.uint8)
    #file_btes --> output --> [255,220,0,255,...]
    image = cv2.imdecode(file_bytes,1)  # Decode to RGB image
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image =  mp.Image(image_format=mp.ImageFormat.SRGB, data= image)


    #Detect objects in the input image.
    detection_result = detector.detect(mp_image)

    #Process the detection result. In this case, visualize it.
    annotated_image = visualize(image, detection_result)
    st.image(annotated_image, caption='Uploaded Image')







