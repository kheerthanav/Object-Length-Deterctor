# Object-Length-Deterctor
This project is a Web-Based Computer Vision Object Measurement Tool built with Flask and OpenCV. Its primary function is to measure the real-world dimensions of objects in images or videos using a known reference object, such as a square card.

Core Features
# # Web Application Interface 🌐
Flask Framework: The project is implemented as a web application using the Flask micro-framework, making it accessible via a web browser.
File Uploads: Users can upload image or video files directly through the web interface.
Allowed Extensions: Supports various image (.png, .jpg, .jpeg) and video (.mp4, .avi, .mov) formats.
Max Size Limit: Implements a 10 MB maximum upload size limit.
Dedicated Upload Routes: Includes separate routes for image (/upload) and video (/upload_video) processing.

# # Computer Vision Measurement 📐
Reference-Based Scaling: The core measurement logic relies on a known reference object (configured as a 5.0 cm×5.0 cm square card by default) to establish a pixels-per-centimeter ratio.
Object Detection and Contour Analysis:
Uses OpenCV to preprocess frames (grayscale, Gaussian blur, Canny edge detection) and find contours of objects.
Identifies the reference object by searching for a contour that is approximately square (aspect ratio between 0.8 and 1.25) and has four approximated vertices.
Detects multiple "other" objects besides the reference object.
Real-World Dimension Calculation:
Measures the dimensions (width and height) of detected objects in pixels.
Converts pixel measurements to centimeters (cm) using the scale factor derived from the reference object.

# # Media Processing Capabilities 🖼️
Image Processing:
Takes an uploaded image, processes it to detect and measure objects.
Outputs an annotated image with bounding boxes and dimensions labeled on the objects.
Video Processing:
Reads a video file frame-by-frame.
Applies the object detection and measurement logic to every frame of the video.
Writes the resulting annotated frames to a new video file. If processing a frame fails, the original frame is written instead.
Results Handling:
Processed (annotated) files are saved to a dedicated static/results folder.
The web interface displays the calculated dimensions (for images) and provides a URL to view the annotated media.

# # Robustness and Utility
File Management: Uses uuid and datetime for unique and time-stamped naming of uploaded and result files, preventing name collisions.
Error Handling: Includes checks for file validity, successful image/video reading, contour detection, and reference object detection, returning informative error messages to the user if processing fails.
Secure Filenames: Employs werkzeug.utils.secure_filename to sanitize uploaded filenames for security.
