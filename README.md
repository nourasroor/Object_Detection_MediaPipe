# MediaPipe Object Detection Project

A comprehensive computer vision project demonstrating real-time object detection using Google's MediaPipe framework. This project includes both a web-based interface for image uploads and a camera-based application for live object detection.

## Features

- **Real-time Object Detection**: Utilize MediaPipe's efficient object detection model for live video streams from your camera.
- **Web Interface**: Upload images and perform object detection through a user-friendly Streamlit web application.
- **High Performance**: Leverages the EfficientDet Lite model for fast and accurate object detection.
- **Customizable Thresholds**: Adjustable confidence score thresholds for detection results.
- **Visualization**: Clear bounding boxes and labels overlaid on detected objects.

## Requirements

- Python 3.8 or higher
- Webcam (for camera-based detection)
- Dependencies listed in `requirements.txt`

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory.

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv clean_cv
   ```

3. **Activate the virtual environment**:
   - On Windows:
     ```bash
     clean_cv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source clean_cv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Web Application (Image Upload)

Run the Streamlit web app for detecting objects in uploaded images:

```bash
streamlit run app.py
```

- Open your browser and navigate to the provided URL.
- Upload an image (JPG, JPEG, or PNG).
- View the detected objects with bounding boxes and confidence scores.

### Camera Application (Real-time Detection)

Run the camera-based application for real-time object detection:

```bash
python app_cam.py
```

- The application will open a camera window showing live object detection.
- Detected objects will be highlighted with bounding boxes and labels.
- Press 'q' to quit the application.

## Project Structure

```
MediaPipe_PROJECT/
├── app.py                 # Streamlit web application for image upload detection
├── app_cam.py             # Camera-based real-time object detection script
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── Models/                # Pre-trained model files
│   └── efficientdet_lite0.tflite
├── Data/                  # Data directory (if applicable)
└── clean_cv/              # Virtual environment directory
```

## Model Information

This project uses the **EfficientDet Lite 0** model from MediaPipe, which is optimized for mobile and edge devices. The model can detect 80 different object categories with high accuracy and low latency.

## Configuration

- **Score Threshold**: Set to 0.5 by default. You can adjust this in the code for different sensitivity levels.
- **Camera Settings**: Frame size is set to 800x700 pixels. Modify `CAM_INDEX` if using multiple cameras.

## Troubleshooting

- Ensure your camera is properly connected and not in use by other applications.
- If the model fails to load, verify the path to `efficientdet_lite0.tflite` in the Models directory.
- For Streamlit issues, ensure the virtual environment is activated and dependencies are installed.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open-source and available under the [MIT License](LICENSE).

## Acknowledgments

- [Google MediaPipe](https://mediapipe.dev/) for the object detection framework
- [Streamlit](https://streamlit.io/) for the web application framework
- [OpenCV](https://opencv.org/) for computer vision utilities