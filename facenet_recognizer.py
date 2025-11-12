#!/usr/bin/env python3
"""
FaceNet-based Face Recognition System for InSight
Integrates the FaceNet model from the (new) folder with the existing attendance system
"""

import cv2
import numpy as np
import os
import json
from datetime import datetime
import urllib.request
import time

# FaceNet imports
try:
    import tensorflow as tf
    from tensorflow.keras.models import model_from_json
    from fr_utils import img_to_encoding
    from inception_blocks_v2 import faceRecoModel
    FACENET_AVAILABLE = True
except ImportError as e:
    print(f"FaceNet import error: {e}")
    FACENET_AVAILABLE = False

# Optional libraries for fallback
try:
    import dlib
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class FaceNetRecognizer:
    """FaceNet-based face recognizer that integrates with InSight attendance system"""
    
    def __init__(self):
        """Initialize the FaceNet recognizer"""
        self.facenet_model = None
        self.face_cascade = None
        self.dnn_net = None
        self.mp_face = None
        
        # Detection parameters
        self.dnn_confidence = 0.60
        self.min_box_size = 40
        self.min_rel_area = 0.0012
        self.aspect_min = 0.65
        self.aspect_max = 1.85
        
        # Runtime modes
        self.registration_mode = False
        self.permissive_mode = False
        self.debug_mode = False
        self.roi_confirm_enabled = True
        self.skin_ratio_threshold_strict = 0.15
        self.skin_ratio_threshold_permissive = 0.10
        
        # Debug information
        self._debug_last = {
            'candidates': [],
            'accepted': [],
            'rejected': []
        }
        self._last_detector = None
        self._current_detector = None
        
        # Initialize models
        self._initialize_facenet()
        self._initialize_detectors()
        
        print(f"FaceNet Recognizer initialized:")
        print(f"  - FaceNet Model: {'✅ Available' if self.facenet_model is not None else '❌ Not available'}")
        print(f"  - OpenCV: ✅ Available")
        print(f"  - face_recognition (HOG): {'✅ Available' if FACE_RECOGNITION_AVAILABLE else '❌ Not available'}")
        print(f"  - MediaPipe Face Detection: {'✅ Available' if self.mp_face is not None else '❌ Not available'}")
        print(f"  - OpenCV DNN (SSD): {'✅ Available' if self.dnn_net is not None else '❌ Not available'}")
    
    def _initialize_facenet(self):
        """Initialize the FaceNet model"""
        if not FACENET_AVAILABLE:
            print("FaceNet not available - falling back to alternative methods")
            return
            
        try:
            # Load FaceNet model architecture and weights
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'facenet_models')
            model_json_path = os.path.join(model_dir, 'model.json')
            model_weights_path = os.path.join(model_dir, 'model.h5')
            
            if os.path.exists(model_json_path) and os.path.exists(model_weights_path):
                # Load model architecture
                with open(model_json_path, 'r') as json_file:
                    loaded_model_json = json_file.read()
                
                # Create model from JSON
                self.facenet_model = model_from_json(loaded_model_json)
                
                # Load weights
                self.facenet_model.load_weights(model_weights_path)
                
                print("FaceNet model loaded successfully")
            else:
                # Try to create model from scratch using inception blocks
                print("Creating FaceNet model from scratch...")
                self.facenet_model = faceRecoModel(input_shape=(3, 96, 96))
                
                if os.path.exists(model_weights_path):
                    self.facenet_model.load_weights(model_weights_path)
                    print("FaceNet weights loaded successfully")
                else:
                    print("FaceNet weights not found - model will use random weights")
                    
        except Exception as e:
            print(f"Error initializing FaceNet model: {e}")
            self.facenet_model = None
    
    def _initialize_detectors(self):
        """Initialize face detection components"""
        # Initialize OpenCV DNN face detector
        self.models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
        self.proto_path = os.path.join(self.models_dir, 'deploy.prototxt')
        self.model_path = os.path.join(self.models_dir, 'res10_300x300_ssd_iter_140000.caffemodel')
        
        self._ensure_dnn_models()
        self._init_dnn_detector()
        
        # Initialize MediaPipe if available
        if MEDIAPIPE_AVAILABLE:
            self.mp_face = mp.solutions.face_detection.FaceDetection(
                model_selection=0, 
                min_detection_confidence=0.5
            )
        
        # Initialize OpenCV Haar cascade as fallback
        try:
            self.cv_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            if self.cv_cascade is not None and self.cv_cascade.empty():
                self.cv_cascade = None
        except Exception:
            self.cv_cascade = None
    
    def _ensure_dnn_models(self):
        """Ensure OpenCV DNN face detector model files exist"""
        try:
            os.makedirs(self.models_dir, exist_ok=True)
            need_proto = not os.path.isfile(self.proto_path)
            need_model = not os.path.isfile(self.model_path)
            
            if need_proto or need_model:
                print("OpenCV DNN models not found. Please ensure they are available in the models directory.")
                
        except Exception as e:
            print(f"Error ensuring DNN models: {e}")
    
    def _init_dnn_detector(self):
        """Initialize OpenCV DNN face detector"""
        if os.path.exists(self.proto_path) and os.path.exists(self.model_path):
            try:
                self.dnn_net = cv2.dnn.readNetFromCaffe(self.proto_path, self.model_path)
                print("OpenCV DNN detector initialized")
            except Exception as e:
                print(f"Error initializing DNN detector: {e}")
                self.dnn_net = None
        else:
            print("DNN model files not found, DNN detector disabled")
            self.dnn_net = None
    
    def _preprocess_image(self, image):
        """Lightweight preprocessing to improve detection"""
        try:
            if image is None or image.size == 0:
                return image
            if len(image.shape) == 2:
                img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = image
            
            # Apply CLAHE for better lighting
            ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            y_eq = clahe.apply(y)
            ycrcb_eq = cv2.merge((y_eq, cr, cb))
            bgr_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
            
            # Mild Gaussian blur to reduce noise
            bgr_out = cv2.GaussianBlur(bgr_eq, (3, 3), 0)
            return bgr_out
        except Exception:
            return image
    
    def set_mode(self, registration=False, permissive=False, debug=False, 
                 roi_confirm_enabled=True, skin_threshold=None):
        """Set runtime modes for the recognizer"""
        self.registration_mode = registration
        self.permissive_mode = permissive
        self.debug_mode = debug
        self.roi_confirm_enabled = roi_confirm_enabled
        
        if skin_threshold is not None:
            self.skin_ratio_threshold_permissive = skin_threshold
            if not permissive:
                self.skin_ratio_threshold_strict = skin_threshold
    
    def detect_faces(self, image_bgr):
        """Detect faces in the image using a single preferred method; apply NMS and spacing filters"""
        if image_bgr is None:
            return []
        
        # Preprocess image
        processed_image = self._preprocess_image(image_bgr)
        
        faces = []
        # Prefer DNN; fallback to MediaPipe; finally Haar
        if self.dnn_net is not None:
            faces = self._detect_faces_dnn(processed_image)
        elif self.mp_face is not None:
            faces = self._detect_faces_mediapipe(processed_image)
        elif self.cv_cascade is not None:
            faces = self._detect_faces_haar(processed_image)

        # Validate size/aspect/area
        valid = []
        for x, y, w, h in faces:
            if self._is_valid_face(x, y, w, h, processed_image.shape):
                valid.append([x, y, w, h])

        # De-duplicate with NMS
        nms = self._nms_boxes(valid, iou_thr=0.60)
        # Enforce min center distance
        spaced = self._enforce_min_distance(nms, min_dist_px=50)
        return spaced
    
    def _detect_faces_dnn(self, image):
        """Detect faces using OpenCV DNN"""
        try:
            h, w = image.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                         (300, 300), (104.0, 177.0, 123.0))
            self.dnn_net.setInput(blob)
            detections = self.dnn_net.forward()
            
            faces = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > self.dnn_confidence:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")
                    faces.append([x1, y1, x2-x1, y2-y1, float(confidence)])
            
            # NMS by confidence
            faces = self._nms_boxes(faces, iou_thr=0.60, has_score=True)
            # Drop scores for compatibility
            faces = [[x, y, w, h] for (x, y, w, h, *_rest) in faces]
            self._last_detector = 'opencv_dnn'
            return faces
        except Exception as e:
            print(f"DNN detection error: {e}")
            return []
    
    def _detect_faces_mediapipe(self, image):
        """Detect faces using MediaPipe"""
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.mp_face.process(rgb_image)
            
            faces = []
            if results.detections:
                h, w = image.shape[:2]
                for detection in results.detections:
                    try:
                        score = float(detection.score[0]) if hasattr(detection, 'score') else 0.0
                    except Exception:
                        score = 0.0
                    # Use unified confidence threshold for MediaPipe as well
                    if score < float(self.dnn_confidence):
                        continue
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    w_box = int(bbox.width * w)
                    h_box = int(bbox.height * h)
                    faces.append([x, y, w_box, h_box, score])
            
            # NMS by score
            faces = self._nms_boxes(faces, iou_thr=0.60, has_score=True)
            faces = [[x, y, w, h] for (x, y, w, h, *_rest) in faces]
            self._last_detector = 'mediapipe'
            return faces
        except Exception as e:
            print(f"MediaPipe detection error: {e}")
            return []
    
    def _detect_faces_haar(self, image):
        """Detect faces using Haar cascade"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.cv_cascade.detectMultiScale(gray, 1.1, 4)
            
            self._last_detector = 'haar'
            return [[x, y, w, h] for (x, y, w, h) in faces]
        except Exception as e:
            print(f"Haar detection error: {e}")
            return []
    
    def _is_valid_face(self, x, y, w, h, image_shape):
        """Check if detected face meets validation criteria"""
        # Check minimum size
        if w < self.min_box_size or h < self.min_box_size:
            return False
        
        # Check aspect ratio
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < self.aspect_min or aspect_ratio > self.aspect_max:
            return False
        
        # Check relative area
        image_area = image_shape[0] * image_shape[1]
        face_area = w * h
        rel_area = face_area / image_area if image_area > 0 else 0
        if rel_area < self.min_rel_area:
            return False
        
        # Check boundaries
        if x < 0 or y < 0 or x + w > image_shape[1] or y + h > image_shape[0]:
            return False
        
        return True

    def _bbox_iou(self, a, b):
        try:
            ax, ay, aw, ah = a[:4]
            bx, by, bw, bh = b[:4]
            ax2, ay2 = ax + aw, ay + ah
            bx2, by2 = bx + bw, by + bh
            ix1, iy1 = max(ax, bx), max(ay, by)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            union = max(1, aw * ah + bw * bh - inter)
            return inter / float(union)
        except Exception:
            return 0.0

    def _nms_boxes(self, boxes, iou_thr=0.60, has_score=False):
        try:
            if not boxes:
                return []
            # Score by confidence or area
            def score(b):
                return float(b[4]) if (has_score and len(b) >= 5) else float(b[2] * b[3])
            idxs = sorted(range(len(boxes)), key=lambda i: score(boxes[i]), reverse=True)
            keep = []
            while idxs:
                i = idxs.pop(0)
                bi = boxes[i]
                keep.append(bi)
                idxs = [j for j in idxs if self._bbox_iou(bi, boxes[j]) <= iou_thr]
            return keep
        except Exception:
            return boxes

    def _enforce_min_distance(self, boxes, min_dist_px=50):
        try:
            if not boxes:
                return []
            kept = []
            centers = []
            for b in boxes:
                x, y, w, h = b[:4]
                cx, cy = x + w * 0.5, y + h * 0.5
                too_close = False
                for (px, py) in centers:
                    if ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 < min_dist_px:
                        too_close = True
                        break
                if not too_close:
                    kept.append(b)
                    centers.append((cx, cy))
            return kept
        except Exception:
            return boxes
    
    def extract_face_encoding(self, image_bgr, face_box):
        """Extract FaceNet embedding from a face region"""
        try:
            x, y, w, h = face_box
            
            # Extract face region
            face_img = image_bgr[y:y+h, x:x+w]
            if face_img.size == 0:
                return None
            
            # Resize to FaceNet input size (96x96)
            face_resized = cv2.resize(face_img, (96, 96))
            
            # Convert to RGB for FaceNet
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            
            # Normalize pixel values
            face_normalized = face_rgb.astype(np.float32) / 255.0
            
            # Use FaceNet model if available
            if self.facenet_model is not None:
                # Prepare input for FaceNet (batch of 1)
                face_input = np.expand_dims(face_normalized, axis=0)
                
                # Get embedding
                embedding = self.facenet_model.predict(face_input, verbose=0)
                
                # Flatten and normalize
                embedding = embedding.flatten()
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                
                return embedding
            else:
                # Fallback to alternative methods
                return self._extract_fallback_encoding(face_img)
                
        except Exception as e:
            print(f"Face encoding extraction error: {e}")
            return self._extract_fallback_encoding(image_bgr[y:y+h, x:x+w] if len(face_box) == 4 else image_bgr)
    
    def _extract_fallback_encoding(self, face_img):
        """Fallback encoding method when FaceNet is not available"""
        try:
            if FACE_RECOGNITION_AVAILABLE:
                # Use face_recognition library
                rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                face_locations = [(0, face_img.shape[1], face_img.shape[0], 0)]  # Full image as face
                encodings = face_recognition.face_encodings(rgb_face, face_locations)
                
                if encodings and len(encodings) > 0:
                    return encodings[0]
            
            # Last resort: create a simple histogram-based encoding
            return self._create_simple_encoding(face_img)
            
        except Exception as e:
            print(f"Fallback encoding error: {e}")
            return self._create_simple_encoding(face_img)
    
    def _create_simple_encoding(self, face_img):
        """Create a simple encoding as last resort"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (64, 64))
            
            # Convert to grayscale
            gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            
            # Create histogram-based features
            hist = cv2.calcHist([gray], [0], None, [128], [0, 256])
            hist = hist.flatten()
            
            # Normalize
            norm = np.linalg.norm(hist)
            if norm > 0:
                hist = hist / norm
            
            # Pad to 128 dimensions if needed
            if len(hist) < 128:
                hist = np.pad(hist, (0, 128 - len(hist)), 'constant')
            elif len(hist) > 128:
                hist = hist[:128]
            
            return hist
            
        except Exception as e:
            print(f"Simple encoding error: {e}")
            return np.zeros(128, dtype=np.float32)
    
    def calculate_distance(self, encoding1, encoding2):
        """Calculate distance between two face encodings"""
        if encoding1 is None or encoding2 is None:
            return float('inf')
        
        try:
            # Use Euclidean distance
            return np.linalg.norm(encoding1 - encoding2)
        except Exception as e:
            print(f"Distance calculation error: {e}")
            return float('inf')
    
    def recognize_faces(self, image_bgr, known_encodings_db, threshold=0.5):
        """
        Recognize faces in image against known encodings database
        
        Args:
            image_bgr: Input image in BGR format
            known_encodings_db: Dictionary of known face encodings {id: encoding}
            threshold: Distance threshold for recognition
            
        Returns:
            List of recognition results [(face_box, person_id, distance), ...]
        """
        results = []
        
        # Detect faces
        faces = self.detect_faces(image_bgr)
        
        if not faces:
            return results
        
        # Process each detected face
        for face_box in faces:
            # Extract encoding
            face_encoding = self.extract_face_encoding(image_bgr, face_box)
            
            if face_encoding is None:
                continue
            
            # Find best match
            best_match_id = None
            best_distance = float('inf')
            
            for person_id, known_encoding in known_encodings_db.items():
                distance = self.calculate_distance(face_encoding, known_encoding)
                if distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id
            
            # Check if match is good enough
            if best_match_id is not None and best_distance < threshold:
                base = max(0.0, 1.0 - (best_distance / threshold))
                conf_pct = min(99.9, 100.0 * (base ** 0.5))
                results.append({
                    'face_box': face_box,
                    'person_id': best_match_id,
                    'distance': best_distance,
                    'confidence': conf_pct
                })
            else:
                # Unknown face
                results.append({
                    'face_box': face_box,
                    'person_id': 'unknown',
                    'distance': best_distance,
                    'confidence': 0.0
                })
        
        return results
    
    def get_status(self):
        """Get current status of the recognizer"""
        return {
            'facenet_available': self.facenet_model is not None,
            'face_recognition_available': FACE_RECOGNITION_AVAILABLE,
            'mediapipe_available': self.mp_face is not None,
            'opencv_dnn_available': self.dnn_net is not None,
            'opencv_haar_available': self.cv_cascade is not None,
            'last_detector_used': self._last_detector,
            'registration_mode': self.registration_mode,
            'permissive_mode': self.permissive_mode,
            'debug_mode': self.debug_mode,
            'min_box_size': self.min_box_size,
            'min_rel_area': self.min_rel_area,
            'dnn_confidence': self.dnn_confidence
        }


# Test function
if __name__ == "__main__":
    print("🧪 Testing FaceNet Recognizer")
    
    # Initialize recognizer
    recognizer = FaceNetRecognizer()
    
    # Test with a simple image (create a dummy image for testing)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test face detection
    faces = recognizer.detect_faces(test_image)
    print(f"Detected {len(faces)} faces in test image")
    
    # Test status
    status = recognizer.get_status()
    print("Recognizer status:", status)
    
    print("✅ FaceNet Recognizer test completed")