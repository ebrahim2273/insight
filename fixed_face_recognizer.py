#!/usr/bin/env python3
"""
Fixed Face Recognition System with consistent encoding and matching
"""
import cv2
import numpy as np
import json
from datetime import datetime
import os
import urllib.request
import time

# Check for optional libraries
try:
    import dlib
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

# Add optional DeepFace embedding
# Delay importing DeepFace to avoid heavy dependencies at module import time
DEEPFACE_AVAILABLE = None  # resolved lazily

# Disable MTCNN to remove heavy TensorFlow/Keras dependency and use lightweight OpenCV only
MTCNN_AVAILABLE = False

# Add optional MediaPipe face detection
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# Lightweight DeepFace throttle
LAST_PROCESS_TIME = 0
PROCESS_INTERVAL = 3  # seconds

def lightweight_face_embedding(face_image):
    """
    Compute a lightweight DeepFace OpenFace embedding with throttling.
    Returns a normalized np.ndarray or None on failure or if throttled.
    """
    global DEEPFACE_AVAILABLE
    try:
        if DEEPFACE_AVAILABLE is None:
            # Attempt import lazily
            from deepface import DeepFace
            DEEPFACE_AVAILABLE = True
        else:
            from deepface import DeepFace
    except Exception as e:
        print(f"DeepFace import error: {e}")
        DEEPFACE_AVAILABLE = False
        return None
    global LAST_PROCESS_TIME
    current_time = time.time()
    if current_time - LAST_PROCESS_TIME < PROCESS_INTERVAL:
        return None
    LAST_PROCESS_TIME = current_time
    try:
        optimized_face = cv2.resize(face_image, (112, 112))
        embedding = DeepFace.represent(
            optimized_face,
            model_name='OpenFace',
            detector_backend='opencv',
            enforce_detection=False,
            align=False
        )
        if embedding and len(embedding) > 0 and isinstance(embedding[0], dict) and 'embedding' in embedding[0]:
            vec = np.array(embedding[0]['embedding'], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        return None
    except Exception as e:
        print(f"DeepFace light error: {e}")
        return None

class FixedFaceRecognizer:
    def __init__(self):
        """Initialize the face recognizer with consistent methods"""
        # Initialize OpenCV face detector (always available)
        self.face_cascade = None  # Haar cascade removed; using dlib HOG via face_recognition
        # Lightweight DNN face detector (ResNet SSD) primary
        self.dnn_net = None
        # Toggle to enable/disable use of OpenCV DNN detector
        # Enabled by default for robust detection across lighting conditions
        self.enable_dnn = True
        self.models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
        self.proto_path = os.path.join(self.models_dir, 'deploy.prototxt')
        self.model_path = os.path.join(self.models_dir, 'res10_300x300_ssd_iter_140000.caffemodel')
        self._ensure_dnn_models()
        self._init_dnn_detector()

        # Optimized detector thresholds for consistent performance
        # Use stable confidence threshold across endpoints
        self.dnn_confidence = 0.60
        # Allow smaller faces but avoid extremely tiny boxes
        self.min_box_size = 20
        # Standardize minimum relative area across endpoints
        self.min_rel_area = 0.0012
        # Aspect ratio bounds for plausible faces
        self.aspect_min = 0.65
        self.aspect_max = 1.85

        # Initialize optional detectors (disabled for lightweight operation)
        self.mtcnn_detector = None

        if FACE_RECOGNITION_AVAILABLE:
            try:
                self.hog_detector = dlib.get_frontal_face_detector()
            except:
                self.hog_detector = None
        else:
            self.hog_detector = None

        # Initialize MediaPipe face detector if available
        if MEDIAPIPE_AVAILABLE:
            # Lower confidence to catch more faces; filtered later by ROI checks
            self.mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        else:
            self.mp_face = None

        # Initialize OpenCV Haar cascade as last-resort fallback (uses built-in XML)
        try:
            self.cv_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if self.cv_cascade is not None and self.cv_cascade.empty():
                self.cv_cascade = None
        except Exception:
            self.cv_cascade = None

        # Runtime mode flags (tunable per endpoint)
        self.registration_mode = False   # When true, use permissive gating for enrollment
        self.permissive_mode = False     # When true, soften confirmations and thresholds
        self.debug_mode = False          # When true, collect rejection/acceptance reasons
        self.roi_confirm_enabled = True  # When false, bypass ROI confirmation entirely
        self.skin_ratio_threshold_strict = 0.15
        self.skin_ratio_threshold_permissive = 0.10
        self._debug_last = {
            'candidates': [],
            'accepted': [],
            'rejected': []
        }

        print(f"Face Recognition initialized:")
        print(f"  - OpenCV: ✅ Available")
        print(f"  - face_recognition (HOG): {'✅ Available' if FACE_RECOGNITION_AVAILABLE else '❌ Not available'}")
        print(f"  - MediaPipe Face Detection: {'✅ Available' if self.mp_face is not None else '❌ Not available'}")
        print(f"  - MTCNN: {'✅ Available' if MTCNN_AVAILABLE else '❌ Not available'}")
        print(f"  - dlib HOG: {'✅ Available' if self.hog_detector else '❌ Not available'}")
        print(f"  - OpenCV DNN (SSD): {'✅ Available' if self.dnn_net is not None else '❌ Not available'}")
        print(f"  - OpenCV Haar Cascade: {'✅ Available' if self.cv_cascade is not None else '❌ Not available'}")
        # Track the last detector used per frame
        self._last_detector = None
        # Track current detector during ROI confirmation for debug attribution
        self._current_detector = None

    def _preprocess_image(self, image):
        """Lightweight preprocessing to improve detection in low light and noise.
        Applies CLAHE on the luminance channel and mild denoising.
        Returns a BGR image of the same size.
        """
        try:
            if image is None or image.size == 0:
                return image
            if len(image.shape) == 2:
                # Grayscale -> make 3-channel for uniform processing
                img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = image
            ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            y_eq = clahe.apply(y)
            ycrcb_eq = cv2.merge((y_eq, cr, cb))
            bgr_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
            # Mild Gaussian blur to reduce sensor noise
            bgr_out = cv2.GaussianBlur(bgr_eq, (3, 3), 0)
            return bgr_out
        except Exception:
            return image

    def _ensure_dnn_models(self):
        """Ensure OpenCV DNN face detector model files exist; download if missing.
        Tries multiple known sources to improve reliability.
        """
        try:
            os.makedirs(self.models_dir, exist_ok=True)
            need_proto = not os.path.isfile(self.proto_path)
            need_model = not os.path.isfile(self.model_path)

            proto_urls = [
                'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
                'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.prototxt',
                'https://github.com/opencv/opencv/blob/4.x/samples/dnn/face_detector/opencv_face_detector.prototxt?raw=true',
                'https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt?raw=true'
            ]
            model_urls = [
                'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel',
                'https://raw.githubusercontent.com/opencv/opencv_3rdparty/master/dnn/opencv_face_detector/res10_300x300_ssd_iter_140000.caffemodel',
                'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_models/master/face_detector/res10_300x300_ssd_iter_140000.caffemodel',
                'https://github.com/opencv/opencv_3rdparty/blob/master/dnn_models/face_detector/res10_300x300_ssd_iter_140000.caffemodel?raw=true'
            ]

            if need_proto:
                for url in proto_urls:
                    try:
                        urllib.request.urlretrieve(url, self.proto_path)
                        if os.path.isfile(self.proto_path) and os.path.getsize(self.proto_path) > 0:
                            break
                    except Exception:
                        continue

            if need_model:
                for url in model_urls:
                    try:
                        urllib.request.urlretrieve(url, self.model_path)
                        if os.path.isfile(self.model_path) and os.path.getsize(self.model_path) > 0:
                            break
                    except Exception:
                        continue
        except Exception:
            # Ignore download failures; detector will remain unavailable
            pass

    def _init_dnn_detector(self):
        """Initialize OpenCV DNN SSD face detector if model files are present."""
        try:
            # Prefer explicitly set paths if present
            proto_candidates = [
                self.proto_path,
                os.path.join(self.models_dir, 'opencv_face_detector.prototxt'),
                os.path.join(self.models_dir, 'deploy.prototxt.txt')
            ]
            model_candidates = [
                self.model_path,
                os.path.join(self.models_dir, 'opencv_face_detector.caffemodel'),
                os.path.join(self.models_dir, 'res10_300x300_ssd_iter_140000_fp16.caffemodel')
            ]

            proto_file = next((p for p in proto_candidates if os.path.isfile(p) and os.path.getsize(p) > 0), None)
            model_file = next((m for m in model_candidates if os.path.isfile(m) and os.path.getsize(m) > 0), None)

            if proto_file and model_file:
                try:
                    self.dnn_net = cv2.dnn.readNetFromCaffe(proto_file, model_file)
                except Exception as e:
                    print(f"OpenCV DNN init failed with proto '{os.path.basename(proto_file)}' and model '{os.path.basename(model_file)}': {e}")
                    self.dnn_net = None
            else:
                self.dnn_net = None
        except Exception as e:
            print(f"OpenCV DNN init unexpected error: {e}")
            self.dnn_net = None


    def _valid_face_box(self, w_box, h_box, w_img, h_img):
        """Validate that a detected box is a plausible face region.
        Applies size, relative area, and aspect ratio checks to filter out noise.
        """
        try:
            if w_box <= 0 or h_box <= 0:
                return False
            # Minimum absolute size in pixels
            if w_box < self.min_box_size or h_box < self.min_box_size:
                return False
            # Minimum relative area vs. full image
            total_area = float(max(1, w_img * h_img))
            rel_area = (w_box * h_box) / total_area
            if rel_area < self.min_rel_area:
                return False
            # Reject extremely large boxes (likely background)
            if rel_area > 0.6:
                return False
            # Aspect ratio bounds (width/height)
            aspect = w_box / float(max(1, h_box))
            if aspect < self.aspect_min or aspect > self.aspect_max:
                return False
            return True
        except Exception:
            return False

    def _confirm_face_in_roi(self, image, x, y, w_box, h_box):
        """Confirm a candidate box contains a face-like pattern using lightweight checks.
        Uses Haar cascade and simple quality gates to suppress wall/edge detections.
        """
        try:
            # Registration mode or explicitly disabled confirmation: accept immediately
            if self.registration_mode or not self.roi_confirm_enabled:
                if self.debug_mode:
                    self._debug_last['accepted'].append({'bbox': [int(x), int(y), int(w_box), int(h_box)], 'reason': 'roi_confirmation_bypassed', 'detector': getattr(self, '_current_detector', None)})
                return True

            H, W = image.shape[:2]
            x1 = max(0, int(x)); y1 = max(0, int(y))
            x2 = min(W, int(x + w_box)); y2 = min(H, int(y + h_box))
            if x2 <= x1 or y2 <= y1:
                return False

            roi = image[y1:y2, x1:x2]
            if roi is None or roi.size == 0:
                return False
            # Use preprocessed ROI for quality checks and cascade
            roi_proc = self._preprocess_image(roi)
            gray = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2GRAY) if (len(roi_proc.shape) == 3 and roi_proc.shape[2] == 3) else roi_proc
            # Basic quality gates: brightness and sharpness
            brightness = float(np.mean(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            # Exclude boxes hugging frame edges (common for false positives) — now with metrics
            margin_w = max(2, int(0.005 * W))
            margin_h = max(2, int(0.005 * H))
            if x1 <= margin_w or y1 <= margin_h or x2 >= (W - margin_w) or y2 >= (H - margin_h):
                if self.debug_mode:
                    self._debug_last['rejected'].append({
                        'bbox': [int(x), int(y), int(w_box), int(h_box)],
                        'reason': 'edge_margin',
                        'detector': getattr(self, '_current_detector', None),
                        'metrics': {
                            'brightness': float(round(brightness, 2)),
                            'sharpness': float(round(sharpness, 2))
                        }
                    })
                return False
            # Gates: soften further if permissive_mode is active
            b_gate = 20.0 if self.permissive_mode else 25.0
            s_gate = 8.0 if self.permissive_mode else 10.0
            if brightness < b_gate or sharpness < s_gate:
                if self.debug_mode:
                    self._debug_last['rejected'].append({
                        'bbox': [int(x), int(y), int(w_box), int(h_box)],
                        'reason': 'low_quality',
                        'detector': getattr(self, '_current_detector', None),
                        'brightness': float(round(brightness, 2)),
                        'sharpness': float(round(sharpness, 2))
                    })
                return False

            # Lightweight skin-tone confirmation in YCrCb
            try:
                ycrcb = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2YCrCb)
                _, cr, cb = cv2.split(ycrcb)
                skin_mask = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))
                skin_ratio = float(np.count_nonzero(skin_mask)) / float(max(1, skin_mask.size))
            except Exception:
                skin_ratio = 0.0

            # Haar cascade confirmation inside ROI (fast and effective for frontal faces)
            if self.cv_cascade is not None:
                detected = self.cv_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
                if len(detected) > 0:
                    if self.debug_mode:
                        self._debug_last['accepted'].append({
                            'bbox': [int(x), int(y), int(w_box), int(h_box)],
                            'reason': 'haar_hit',
                            'detector': getattr(self, '_current_detector', None),
                            'metrics': {
                                'brightness': float(round(brightness, 2)),
                                'sharpness': float(round(sharpness, 2)),
                                'skin_ratio': float(round(skin_ratio, 4)),
                                'cascade_hit': True
                            }
                        })
                    return True
                # If cascade available but no hits, reject unless skin ratio is convincing
                threshold = self.skin_ratio_threshold_permissive if self.permissive_mode else self.skin_ratio_threshold_strict
                if skin_ratio >= threshold:
                    if self.debug_mode:
                        self._debug_last['accepted'].append({
                            'bbox': [int(x), int(y), int(w_box), int(h_box)],
                            'reason': 'skin_ratio_ok',
                            'detector': getattr(self, '_current_detector', None),
                            'metrics': {
                                'brightness': float(round(brightness, 2)),
                                'sharpness': float(round(sharpness, 2)),
                                'skin_ratio': float(round(skin_ratio, 4)),
                                'cascade_hit': False
                            }
                        })
                    return True
                if self.debug_mode:
                    self._debug_last['rejected'].append({
                        'bbox': [int(x), int(y), int(w_box), int(h_box)],
                        'reason': 'cascade_no_hit_skin_low',
                        'detector': getattr(self, '_current_detector', None),
                        'metrics': {
                            'brightness': float(round(brightness, 2)),
                            'sharpness': float(round(sharpness, 2)),
                            'skin_ratio': float(round(skin_ratio, 4)),
                            'cascade_hit': False
                        }
                    })
                return False

            # If cascade unavailable, accept only if skin ratio is convincing
            threshold = self.skin_ratio_threshold_permissive if self.permissive_mode else self.skin_ratio_threshold_strict
            ok = skin_ratio >= threshold
            if self.debug_mode:
                (self._debug_last['accepted'] if ok else self._debug_last['rejected']).append({
                    'bbox': [int(x), int(y), int(w_box), int(h_box)],
                    'reason': ('skin_ratio_ok' if ok else 'skin_ratio_low'),
                    'detector': getattr(self, '_current_detector', None),
                    'metrics': {
                        'brightness': float(round(brightness, 2)),
                        'sharpness': float(round(sharpness, 2)),
                        'skin_ratio': float(round(skin_ratio, 4)),
                        'cascade_hit': False
                    }
                })
            return ok
        except Exception:
            return False

    def detect_faces(self, image):
        """Detect faces using a unified pipeline: OpenCV DNN (SSD) primary, then HOG, MediaPipe, and Haar cascade fallback."""
        faces = []
        if self.debug_mode:
            self._debug_last = {'candidates': [], 'accepted': [], 'rejected': []}
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        h_img, w_img = rgb_image.shape[:2]

        # Primary: OpenCV DNN SSD face detector (robust across lighting)
        try:
            if self.enable_dnn and self.dnn_net is not None:
                img_for_dnn = self._preprocess_image(image)
                (h, w) = img_for_dnn.shape[:2]
                blob = cv2.dnn.blobFromImage(cv2.resize(img_for_dnn, (300, 300)), 1.0,
                                              (300, 300), (104.0, 177.0, 123.0))
                self.dnn_net.setInput(blob)
                detections = self.dnn_net.forward()
                for i in range(0, detections.shape[2]):
                    confidence = detections[0, 0, i, 2]
                    if confidence >= self.dnn_confidence:
                        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                        (x1, y1, x2, y2) = box.astype("int")
                        x = int(max(0, x1))
                        y = int(max(0, y1))
                        w_box = int(max(0, x2 - x1))
                        h_box = int(max(0, y2 - y1))
                        if self._valid_face_box(w_box, h_box, w_img, h_img):
                            if self.debug_mode:
                                self._debug_last['candidates'].append({'detector': 'opencv_dnn_ssd', 'bbox': [x, y, w_box, h_box], 'confidence': float(confidence)})
                            self._current_detector = 'opencv_dnn_ssd'
                            if self._confirm_face_in_roi(image, x, y, w_box, h_box):
                                faces.append((x, y, w_box, h_box))
                if faces:
                    self._last_detector = 'opencv_dnn_ssd'
                    return faces
        except Exception as e:
            print(f"OpenCV DNN detection failed: {e}")

        # Preferred: face_recognition with HOG
        if FACE_RECOGNITION_AVAILABLE:
            try:
                face_locations = face_recognition.face_locations(rgb_image, model="hog")
                for (top, right, bottom, left) in face_locations:
                    x = int(left)
                    y = int(top)
                    w_box = int(right - left)
                    h_box = int(bottom - top)
                    if self._valid_face_box(w_box, h_box, w_img, h_img):
                        if self.debug_mode:
                            self._debug_last['candidates'].append({'detector': 'face_recognition', 'bbox': [x, y, w_box, h_box]})
                        # Confirm unless bypassed by registration/permissive flags
                        self._current_detector = 'face_recognition'
                        if self._confirm_face_in_roi(image, x, y, w_box, h_box):
                            faces.append((x, y, w_box, h_box))
                if faces:
                    self._last_detector = 'face_recognition'
                    return faces
            except Exception as e:
                print(f"face_recognition detection failed: {e}")

        # Fallback: MediaPipe BlazeFace detector if available
        try:
            if self.mp_face is not None:
                h, w = rgb_image.shape[:2]
                results = self.mp_face.process(rgb_image)
                if results and results.detections:
                    for det in results.detections:
                        bbox = det.location_data.relative_bounding_box
                        x = int(max(0, bbox.xmin * w))
                        y = int(max(0, bbox.ymin * h))
                        w_box = int(max(0, bbox.width * w))
                        h_box = int(max(0, bbox.height * h))
                        if self._valid_face_box(w_box, h_box, w_img, h_img):
                            if self.debug_mode:
                                self._debug_last['candidates'].append({'detector': 'mediapipe', 'bbox': [x, y, w_box, h_box]})
                            self._current_detector = 'mediapipe'
                            if self._confirm_face_in_roi(image, x, y, w_box, h_box):
                                faces.append((x, y, w_box, h_box))
                    if faces:
                        self._last_detector = 'mediapipe'
                        return faces
        except Exception as e:
            print(f"MediaPipe detection failed: {e}")

        # Fallback: dlib HOG directly if available
        try:
            if self.hog_detector is not None:
                dets = self.hog_detector(rgb_image, 1)
                for d in dets:
                    x, y, w_det, h_det = d.left(), d.top(), d.width(), d.height()
                    if self._valid_face_box(w_det, h_det, w_img, h_img):
                        if self.debug_mode:
                            self._debug_last['candidates'].append({'detector': 'dlib_hog', 'bbox': [x, y, w_det, h_det]})
                        self._current_detector = 'dlib_hog'
                        if self._confirm_face_in_roi(image, x, y, w_det, h_det):
                            faces.append((x, y, w_det, h_det))
                if faces:
                    self._last_detector = 'dlib_hog'
                    return faces
        except Exception as e:
            print(f"dlib HOG detection failed: {e}")

        # Final fallback: OpenCV Haar cascade on preprocessed grayscale
        try:
            if self.cv_cascade is not None and not faces:
                proc = self._preprocess_image(image)
                gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY) if (len(proc.shape) == 3 and proc.shape[2] == 3) else proc
                detected = self.cv_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(self.min_box_size, self.min_box_size))
                for (x, y, w_box, h_box) in detected:
                    if self._valid_face_box(int(w_box), int(h_box), w_img, h_img):
                        if self.debug_mode:
                            self._debug_last['candidates'].append({'detector': 'haar_cascade', 'bbox': [int(x), int(y), int(w_box), int(h_box)]})
                        self._current_detector = 'haar_cascade'
                        if self._confirm_face_in_roi(image, int(x), int(y), int(w_box), int(h_box)):
                            faces.append((int(x), int(y), int(w_box), int(h_box)))
                if faces:
                    self._last_detector = 'haar_cascade'
                    return faces
        except Exception as e:
            print(f"Haar cascade detection failed: {e}")

        self._last_detector = 'none'
        return faces

    def set_mode(self, registration=False, permissive=False, debug=False, roi_confirm_enabled=None, skin_threshold=None):
        """Configure runtime detection/confirmation mode flags."""
        try:
            self.registration_mode = bool(registration)
            self.permissive_mode = bool(permissive)
            self.debug_mode = bool(debug)
            if roi_confirm_enabled is not None:
                self.roi_confirm_enabled = bool(roi_confirm_enabled)
            if skin_threshold is not None:
                try:
                    thr = float(skin_threshold)
                    self.skin_ratio_threshold_strict = thr
                    # Keep permissive threshold slightly lower than strict
                    self.skin_ratio_threshold_permissive = max(0.05, thr - 0.05)
                except Exception:
                    pass
        except Exception:
            pass

    def extract_face_encoding(self, image, face_location=None):
        """Extract face embedding using DeepFace OpenFace with throttle; fallback to face_recognition/custom."""
        # If no face location provided, detect first face
        if face_location is None:
            faces = self.detect_faces(image)
            if not faces:
                return None
            face_location = faces[0]
        x, y, w, h = face_location
        # Crop ROI with minimal padding
        padding = max(5, min(w, h) // 10)
        x1 = max(0, int(x - padding)); y1 = max(0, int(y - padding))
        x2 = min(image.shape[1], int(x + w + padding)); y2 = min(image.shape[0], int(y + h + padding))
        face_roi = image[y1:y2, x1:x2]
        if face_roi.size > 0:
            emb = lightweight_face_embedding(face_roi)
            if emb is not None:
                return emb
        # Preferred: dlib/face_recognition embeddings if DeepFace throttled or fails
        if FACE_RECOGNITION_AVAILABLE:
            try:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if (len(image.shape) == 3 and image.shape[2] == 3) else image
                top, right, bottom, left = int(y), int(x + w), int(y + h), int(x)
                encodings = face_recognition.face_encodings(
                    rgb_image,
                    known_face_locations=[(top, right, bottom, left)]
                )
                if encodings:
                    return np.array(encodings[0], dtype=np.float32)
            except Exception as e:
                print(f"face_recognition encoding failed: {e}")
        # Final fallback to custom features (kept for robustness)
        return self.extract_custom_features(image, face_location)

    def extract_custom_features(self, image, face_location):
        """Fallback: simple, consistent features when deep embeddings are unavailable."""
        try:
            x, y, w, h = face_location
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            padding = max(5, min(w, h) // 10)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(gray.shape[1], x + w + padding)
            y2 = min(gray.shape[0], y + h + padding)
            face_roi = gray[y1:y2, x1:x2]
            if face_roi.size == 0:
                return None
            face_resized = cv2.resize(face_roi, (64, 64))
            # Normalize and extract HOG-like gradients using Sobel
            gx = cv2.Sobel(face_resized, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(face_resized, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            mag_norm = mag / (np.max(mag) + 1e-7)
            # Intensity histogram
            hist = cv2.calcHist([face_resized], [0], None, [32], [0, 256]).flatten()
            hist_norm = hist / (np.sum(hist) + 1e-7)
            # Concatenate raw features
            raw = np.concatenate([mag_norm.flatten(), hist_norm]).astype(np.float32)
            # Produce stable 128-D embedding via block-averaging and padding/truncation
            L = raw.shape[0]
            if L >= 128:
                chunks = np.array_split(raw, 128)
                emb128 = np.array([c.mean() for c in chunks], dtype=np.float32)
            else:
                pad = np.zeros(128 - L, dtype=np.float32)
                emb128 = np.concatenate([raw, pad]).astype(np.float32)
            # L2 normalize for consistency
            norm = np.linalg.norm(emb128)
            if norm > 0:
                emb128 = emb128 / norm
            return emb128
        except Exception as e:
            print(f"Encoding extraction error: {e}")
            return None

    def calculate_distance(self, encoding1, encoding2):
        """Calculate Euclidean distance between two embeddings"""
        enc1 = np.array(encoding1, dtype=np.float32)
        enc2 = np.array(encoding2, dtype=np.float32)
        min_len = min(enc1.shape[0], enc2.shape[0])
        enc1 = enc1[:min_len]
        enc2 = enc2[:min_len]
        return float(np.linalg.norm(enc1 - enc2))

    def register_student(self, images, student_name, student_id):
        """Register a student with multiple images"""
        all_encodings = []
        successful_images = 0

        print(f"Registering {student_name} with {len(images)} images...")

        for i, image in enumerate(images):
            try:
                faces = self.detect_faces(image)
                if not faces:
                    print(f"  Image {i+1}: No faces detected")
                    continue
                encoding = self.extract_face_encoding(image, faces[0])
                if encoding is not None:
                    all_encodings.append(np.array(encoding, dtype=np.float32).tolist())
                    successful_images += 1
                    print(f"  Image {i+1}: ✅ Encoding extracted ({len(np.array(encoding))} features)")
                else:
                    print(f"  Image {i+1}: ❌ Failed to extract encoding")
            except Exception as e:
                print(f"  Image {i+1}: Error - {e}")
                continue

        print(f"Registration complete: {successful_images}/{len(images)} images processed")
        print(f"Total encodings: {len(all_encodings)}")
        return all_encodings

    def recognize_faces(self, image, known_encodings_db, confidence_threshold=0.6):
        """Recognize faces in an image"""
        faces = self.detect_faces(image)
        if not faces:
            return []
        recognized_faces = []
        for face_location in faces:
            face_encoding = self.extract_face_encoding(image, face_location)
            if face_encoding is None:
                continue
            best_match = None
            min_distance = float('inf')
            for student_id, student_data in known_encodings_db.items():
                if not student_data.get('encodings'):
                    continue
                distances = []
                for stored_encoding in student_data['encodings']:
                    try:
                        distance = self.calculate_distance(face_encoding, stored_encoding)
                        distances.append(distance)
                    except Exception:
                        continue
                if distances:
                    min_student_distance = min(distances)
                    if min_student_distance < min_distance:
                        min_distance = min_student_distance
                        best_match = {
                            'student_id': student_id,
                            'name': student_data['name'],
                            'distance': min_student_distance,
                            'all_distances': distances
                        }
            # Determine threshold based on embedding type length
            enc_len = len(np.array(face_encoding))
            if enc_len == 128:
                threshold = 1.0
            else:
                threshold = 1.2
            if best_match and min_distance < threshold:
                confidence = max(0.1, (1.0 - min_distance / threshold) * 100)
                confidence = min(99.9, confidence)
                recognized_faces.append({
                    'student_id': best_match['student_id'],
                    'name': best_match['name'],
                    'confidence': confidence,
                    'distance': min_distance,
                    'threshold': threshold,
                    'bbox': face_location,
                    'encoding_type': 'face_recognition' if FACE_RECOGNITION_AVAILABLE and enc_len == 128 else 'custom'
                })
            else:
                recognized_faces.append({
                    'student_id': None,
                    'name': 'Unknown',
                    'confidence': 0.0,
                    'distance': min_distance if best_match else float('inf'),
                    'threshold': threshold,
                    'bbox': face_location,
                    'encoding_type': 'face_recognition' if FACE_RECOGNITION_AVAILABLE and enc_len == 128 else 'custom'
                })
        return recognized_faces

class FaceNetRecognizer(FixedFaceRecognizer):
    def get_embeddings_and_boxes(self, pil_image):
        """Return embeddings and bounding boxes for all faces in a PIL image.
        Each item is a dict: {'embedding': np.ndarray or None, 'bbox': (x, y, w, h)}
        """
        try:
            import numpy as np
            import cv2
            # Convert PIL RGB to BGR numpy array to align with internal assumptions
            np_img_rgb = np.array(pil_image)
            bgr_img = cv2.cvtColor(np_img_rgb, cv2.COLOR_RGB2BGR)

            faces = self.detect_faces(bgr_img)
            results = []
            for face_loc in faces:
                enc = self.extract_face_encoding(bgr_img, face_loc)
                if enc is not None:
                    enc_arr = np.array(enc, dtype=np.float32)
                    norm = np.linalg.norm(enc_arr)
                    if norm > 0:
                        enc_arr = enc_arr / norm
                else:
                    enc_arr = None
                x, y, w, h = face_loc
                results.append({
                    'embedding': enc_arr,
                    'bbox': (int(x), int(y), int(w), int(h))
                })
            return results
        except Exception:
            return []

# Test the fixed recognizer
if __name__ == "__main__":
    import sqlite3
    
    print("🔧 TESTING FIXED FACE RECOGNIZER")
    print("=" * 50)
    
    # Initialize recognizer
    recognizer = FixedFaceRecognizer()
    
    # Load student data from database
    conn = sqlite3.connect('attendance_enhanced.db')
    cursor = conn.cursor()
    cursor.execute('SELECT student_id, name, face_encodings FROM students')
    students = cursor.fetchall()
    
    encodings_db = {}
    for student_id, name, face_encodings in students:
        if face_encodings:
            try:
                encodings = json.loads(face_encodings)
                encodings_db[student_id] = {
                    'name': name,
                    'encodings': encodings
                }
                print(f"Loaded {len(encodings)} encodings for {name}")
            except json.JSONDecodeError:
                print(f"Failed to parse encodings for {name}")
    
    conn.close()
    
    if not encodings_db:
        print("❌ No student encodings found!")
    else:
        print(f"✅ Loaded encodings for {len(encodings_db)} students")
        
        # Test with a simple synthetic image
        test_img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(test_img, (100, 100), 80, (200, 200, 200), -1)
        cv2.circle(test_img, (80, 80), 10, (0, 0, 0), -1)
        cv2.circle(test_img, (120, 80), 10, (0, 0, 0), -1)
        cv2.ellipse(test_img, (100, 120), (20, 10), 0, 0, 180, (0, 0, 0), 2)
        
        results = recognizer.recognize_faces(test_img, encodings_db)
        print(f"\n🧪 Test recognition results: {len(results)} faces detected")
        
        for result in results:
            print(f"  - {result['name']}: {result['confidence']:.1f}% confidence")