import os
import uuid
from datetime import datetime
from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
import cv2
import numpy as np

# ------------------------------
# CONFIG
# ------------------------------
UPLOAD_FOLDER = "static/uploads"
RESULTS_FOLDER = "static/results"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}
REF_SIZE_CM = 5.0  # reference card size (5 x 5 cm)

# Create folders if not exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULTS_FOLDER"] = RESULTS_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload


# ------------------------------
# Helper Functions
# ------------------------------
def allowed_file(filename):
    """Check if uploaded file is allowed"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def process_image_frame(frame, ref_size_cm=REF_SIZE_CM):
    """Process a single frame and annotate multiple objects"""
    orig = frame.copy()

    # ---------- Preprocess ----------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 150)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    # ---------- Find contours ----------
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]

    if not cnts:
        raise ValueError("No contours found in frame.")

    # Sort by area
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    # ---------- Detect reference (square card) ----------
    ref_contour = None
    ref_box = None

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 1000:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            box = cv2.minAreaRect(c)
            (w, h) = box[1]

            if w == 0 or h == 0:
                continue

            aspect = max(w, h) / min(w, h)
            if 0.8 <= aspect <= 1.25:  # roughly square
                ref_contour = c
                ref_box = box
                break

    # Fallback if no reference detected
    if ref_contour is None:
        ref_contour = cnts[0]
        ref_box = cv2.minAreaRect(ref_contour)

    ref_width_px = max(ref_box[1])
    if ref_width_px == 0:
        raise ValueError("Reference detection failed (zero pixels).")

    pixels_per_cm = ref_width_px / float(ref_size_cm)

    # ---------- Detect other objects ----------
    area_ref = cv2.contourArea(ref_contour)
    other_cnts = [c for c in cnts if abs(cv2.contourArea(c) - area_ref) > 1e-3]

    if not other_cnts:
        raise ValueError("Couldn't find any object other than the reference.")

    # ---------- Annotate ----------
    def draw_box(img, box, color=(0, 255, 0), thickness=2):
        pts = cv2.boxPoints(box)
        pts = pts.astype(int)
        cv2.drawContours(img, [pts], -1, color, thickness)

    # Draw reference (blue)
    draw_box(orig, ref_box, color=(255, 0, 0))

    results = []
    for obj_contour in other_cnts:
        obj_box = cv2.minAreaRect(obj_contour)
        (obj_w_px, obj_h_px) = obj_box[1]
        if obj_w_px == 0 or obj_h_px == 0:
            continue

        obj_w_cm = obj_w_px / pixels_per_cm
        obj_h_cm = obj_h_px / pixels_per_cm

        # Draw object (green)
        draw_box(orig, obj_box, color=(0, 255, 0))

        # Label object
        cx, cy = int(obj_box[0][0]), int(obj_box[0][1])
        label = f"{obj_w_cm:.2f} x {obj_h_cm:.2f} cm"
        cv2.putText(orig, label, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        results.append((obj_w_cm, obj_h_cm))

    return orig, results


def process_image(image_path, ref_size_cm=REF_SIZE_CM):
    """Process uploaded image file and save annotated result"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read image.")

    annotated, results = process_image_frame(image, ref_size_cm)

    # Save result image
    base = os.path.basename(image_path)
    result_fname = f"result_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{base}"
    result_path = os.path.join(app.config["RESULTS_FOLDER"], result_fname)
    cv2.imwrite(result_path, annotated)

    # Return only the first object's size for display (keep backward compatibility)
    if results:
        w_cm, h_cm = results[0]
    else:
        w_cm, h_cm = 0, 0

    return float(w_cm), float(h_cm), result_fname


def process_video(video_path, ref_size_cm=REF_SIZE_CM):
    """Process a video file and save annotated video"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    base = os.path.basename(video_path)
    result_fname = f"result_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{base}"
    result_path = os.path.join(app.config["RESULTS_FOLDER"], result_fname)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(result_path, fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        try:
            annotated, _ = process_image_frame(frame, ref_size_cm)
            out.write(annotated)
        except Exception:
            out.write(frame)  # write original if fails

    cap.release()
    out.release()
    return result_fname


# ------------------------------
# Routes
# ------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return "No file part", 400

    file = request.files["image"]
    if file.filename == "":
        return "No selected file", 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filename = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        try:
            w_cm, h_cm, result_fname = process_image(save_path)
        except Exception as e:
            return f"Error processing image: {str(e)}", 400

        result_url = url_for("static", filename=f"results/{result_fname}")
        return render_template(
            "result.html",
            width_cm=f"{w_cm:.2f}",
            height_cm=f"{h_cm:.2f}",
            result_url=result_url
        )

    return "Invalid file type", 400


@app.route("/upload_video", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return "No file part", 400

    file = request.files["video"]
    if file.filename == "":
        return "No selected file", 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filename = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        try:
            result_fname = process_video(save_path)
        except Exception as e:
            return f"Error processing video: {str(e)}", 400

        result_url = url_for("static", filename=f"results/{result_fname}")
        return render_template("result_video.html", result_url=result_url)

    return "Invalid file type", 400


# ------------------------------
# Run App
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

