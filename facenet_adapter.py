#!/usr/bin/env python3
"""
FaceNet Adapter for InSight
Makes the new FaceNet recognizer compatible with the existing FixedFaceRecognizer interface
"""

import cv2
import numpy as np
import json
import os
import math
try:
    import face_recognition as _fr
    _FR_AVAILABLE = True
except Exception:
    _FR_AVAILABLE = False
# Be resilient to recognizer import failures to allow the web app to start
try:
    from facenet_recognizer import FaceNetRecognizer as NewFaceNetRecognizer
    _FACENET_AVAILABLE = True
except Exception:
    NewFaceNetRecognizer = None
    _FACENET_AVAILABLE = False

# Compatibility constants
FACE_RECOGNITION_AVAILABLE = bool(_FACENET_AVAILABLE)  # Reflect actual availability
FixedFaceRecognizer = None  # This will be replaced by FaceNetAdapter


class FaceNetAdapter:
    """Adapter to make the new FaceNet recognizer compatible with existing FixedFaceRecognizer interface"""
    
    def __init__(self):
        """Initialize the FaceNet adapter"""
        # Initialize the new FaceNet recognizer (or gracefully degrade)
        if NewFaceNetRecognizer is not None:
            self.facenet_recognizer = NewFaceNetRecognizer()
        else:
            self.facenet_recognizer = None
        
        # Copy all the interface properties from FixedFaceRecognizer for compatibility
        self.registration_mode = False
        self.permissive_mode = False
        self.debug_mode = False
        self.roi_confirm_enabled = True
        self.skin_ratio_threshold_strict = 0.15
        self.skin_ratio_threshold_permissive = 0.10
        
        # Detection parameters (copy from FixedFaceRecognizer)
        self.dnn_confidence = 0.60
        self.min_box_size = 20
        self.min_rel_area = 0.0012
        self.aspect_min = 0.65
        self.aspect_max = 1.85
        
        # Debug tracking
        self._debug_last = {
            'candidates': [],
            'accepted': [],
            'rejected': []
        }
        self._last_detector = None
        self._current_detector = None
        
        # Face detection components (for compatibility)
        self.face_cascade = None
        self.dnn_net = getattr(self.facenet_recognizer, 'dnn_net', None)
        self.cv_cascade = getattr(self.facenet_recognizer, 'cv_cascade', None)
        self.hog_detector = None
        self.mp_face = getattr(self.facenet_recognizer, 'mp_face', None)
        self.mtcnn_detector = None
        
        # Detection flags
        self.enable_dnn = bool(self.facenet_recognizer)

        if self.facenet_recognizer is None:
            print("FaceNet Adapter initialized in degraded mode - recognizer unavailable")
        else:
            print("FaceNet Adapter initialized - replacing FixedFaceRecognizer with FaceNet-based system")
    
    def set_mode(self, registration=False, permissive=False, debug=False, 
                 roi_confirm_enabled=None, skin_threshold=None):
        """Set runtime modes (compatible with FixedFaceRecognizer interface)"""
        self.registration_mode = bool(registration)
        self.permissive_mode = bool(permissive)
        self.debug_mode = bool(debug)
        
        if roi_confirm_enabled is not None:
            self.roi_confirm_enabled = bool(roi_confirm_enabled)
        
        if skin_threshold is not None:
            try:
                thr = float(skin_threshold)
                self.skin_ratio_threshold_strict = thr
                self.skin_ratio_threshold_permissive = max(0.05, thr - 0.05)
            except Exception:
                pass
        
        # Forward to underlying recognizer
        self.facenet_recognizer.set_mode(
            registration=registration,
            permissive=permissive,
            debug=debug,
            roi_confirm_enabled=roi_confirm_enabled,
            skin_threshold=skin_threshold
        )
    
    def detect_faces(self, image):
        """Detect faces using the new FaceNet recognizer (compatible interface)"""
        # Reset debug info
        if self.debug_mode:
            self._debug_last = {'candidates': [], 'accepted': [], 'rejected': []}
        
        # Use the new FaceNet recognizer's detection
        if not self.facenet_recognizer:
            return []
        faces = self.facenet_recognizer.detect_faces(image)
        
        # Convert to tuple format expected by existing code
        face_tuples = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        
        # Update debug info if needed
        if self.debug_mode:
            for face in face_tuples:
                self._debug_last['accepted'].append({
                    'bbox': list(face),
                    'reason': 'facenet_detection',
                    'detector': self.facenet_recognizer._last_detector
                })
        
        return face_tuples
    
    def extract_face_encoding(self, image, face_location=None):
        """Extract face encoding using FaceNet (compatible interface)"""
        if not self.facenet_recognizer:
            return None
        if face_location is None:
            # Detect face first if not provided
            faces = self.detect_faces(image)
            if not faces:
                return None
            face_location = faces[0]
        # Align and enhance the face crop before encoding
        try:
            aligned = self._align_face(image, face_location)
            # Call underlying extractor on aligned crop using full-image box
            h, w = aligned.shape[:2]
            encoding = self.facenet_recognizer.extract_face_encoding(aligned, (0, 0, w, h))
            return encoding
        except Exception:
            # Fallback to original behavior
            encoding = self.facenet_recognizer.extract_face_encoding(image, face_location)
            return encoding
    
    def calculate_distance(self, encoding1, encoding2):
        """Calculate distance between encodings with safety checks and dimension trim"""
        try:
            e1 = np.array(encoding1, dtype=np.float32)
            e2 = np.array(encoding2, dtype=np.float32)
            if e1.ndim == 0 or e2.ndim == 0:
                return float('inf')
            m = min(e1.shape[0], e2.shape[0])
            if m <= 0:
                return float('inf')
            e1 = e1[:m]
            e2 = e2[:m]
            return float(np.linalg.norm(e1 - e2))
        except Exception:
            return float('inf')
    
    def register_student(self, images, student_name, student_id):
        """Register a student with multiple images (compatible interface)"""
        all_encodings = []
        successful_images = 0
        
        print(f"Registering {student_name} with {len(images)} images using FaceNet...")
        
        for i, image in enumerate(images):
            try:
                faces = self.detect_faces(image)
                if not faces:
                    print(f"  Image {i+1}: No faces detected")
                    continue
                # Assess quality and alignment on the first detected face
                q = self._assess_quality(image, faces[0])
                if q['brightness'] < 40 or q['sharpness'] < 60 or q['rel_area'] < 0.006:
                    print(f"  Image {i+1}: ⚠️ Low quality (brightness {q['brightness']:.1f}, sharpness {q['sharpness']:.1f}, area {q['rel_area']:.4f}) - skipping")
                    continue
                encoding = self.extract_face_encoding(image, faces[0])
                if encoding is not None:
                    all_encodings.append(np.array(encoding, dtype=np.float32).tolist())
                    successful_images += 1
                    print(f"  Image {i+1}: ✅ FaceNet encoding extracted ({len(np.array(encoding))} features)")
                else:
                    print(f"  Image {i+1}: ❌ Failed to extract FaceNet encoding")
            except Exception as e:
                print(f"  Image {i+1}: Error - {e}")
                continue
        
        print(f"FaceNet registration complete: {successful_images}/{len(images)} images processed")
        print(f"Total FaceNet encodings: {len(all_encodings)}")
        return all_encodings
    
    def recognize_faces(self, image, known_encodings_db, confidence_threshold=0.50):
        """Recognize faces using FaceNet (compatible interface)"""
        if not self.facenet_recognizer:
            return []
        faces = self.detect_faces(image)
        if not faces:
            return []
        
        recognized_faces = []
        for face_location in faces:
            # Quality assessment to reject poor detections (slightly more permissive)
            q = self._assess_quality(image, face_location)
            if q['brightness'] < 30 or q['sharpness'] < 40 or q['rel_area'] < 0.004:
                recognized_faces.append({
                    'student_id': None,
                    'name': 'Unknown',
                    'confidence': 0.0,
                    'distance': float('inf'),
                    'threshold': confidence_threshold,
                    'bbox': face_location,
                    'encoding_type': 'facenet',
                    'quality_score': (q['brightness'] + q['sharpness']) * 0.5
                })
                continue

            face_encoding = self.extract_face_encoding(image, face_location)
            if face_encoding is None:
                continue
            
            best_match = None
            min_distance = float('inf')
            best_match_student_vec_norms = None
            
            for student_id, student_data in known_encodings_db.items():
                if not student_data.get('encodings'):
                    continue
                
                distances = []
                vec_norms = []
                for stored_encoding in student_data['encodings']:
                    try:
                        distance = self.calculate_distance(face_encoding, stored_encoding)
                        distances.append(distance)
                        try:
                            vec_norms.append(float(np.linalg.norm(np.array(stored_encoding, dtype=np.float32))))
                        except Exception:
                            vec_norms.append(float('nan'))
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
                        best_match_student_vec_norms = vec_norms
            
            # Dynamic threshold selection based on encoding family
            enc = np.array(face_encoding, dtype=np.float32)
            enc_len = int(enc.shape[0])
            enc_norm = float(np.linalg.norm(enc)) if enc_len > 0 else float('nan')
            # Defaults: FaceNet-like
            threshold = float(confidence_threshold)
            family = 'facenet_like'
            # For 128-D encodings, use 0.60 like face_recognition typical threshold
            if enc_len == 128:
                family = 'fr_like'
                threshold = 0.60
            else:
                # For FaceNet-like embeddings, 0.55 is a good practical threshold
                threshold = max(threshold, 0.55)

            matched = bool(best_match and (min_distance < threshold))
            base = max(0.0, 1.0 - (min_distance / max(1e-6, threshold)))
            # Slightly more generous confidence curve to better reflect FR-like distances
            confidence = min(99.9, 100.0 * (base ** 0.30))
            # Require confidence >= 75% for recognized to improve stability
            if matched and confidence >= 75.0:
                recognized_faces.append({
                    'student_id': best_match['student_id'],
                    'name': best_match['name'],
                    'confidence': confidence,
                    'distance': min_distance,
                    'threshold': threshold,
                    'bbox': face_location,
                    'encoding_type': ('facenet' if family == 'facenet_like' else 'fr_like'),
                    'quality_score': (q['brightness'] + q['sharpness']) * 0.5,
                    'enc_len': enc_len,
                    'enc_norm': enc_norm,
                    'best_name': best_match['name'],
                    'top3_distances': sorted(best_match.get('all_distances', []))[:3],
                    'reason': 'matched'
                })
            else:
                reason = 'distance_too_high' if best_match else 'no_candidates'
                if matched and confidence < 80.0:
                    reason = 'confidence_below_85'
                # Debug output for matching process
                if self.debug_mode:
                    try:
                        print(f"[MatchDebug] face_len={enc_len} norm={enc_norm:.3f} family={family} best={best_match['name'] if best_match else 'None'} min_d={min_distance:.3f} thr={threshold:.3f} conf={confidence:.1f} -> {reason}")
                    except Exception:
                        pass
                recognized_faces.append({
                    'student_id': None,
                    'name': 'Unknown',
                    'confidence': 0.0,
                    'distance': min_distance if best_match else float('inf'),
                    'threshold': threshold,
                    'bbox': face_location,
                    'encoding_type': ('facenet' if family == 'facenet_like' else 'fr_like'),
                    'quality_score': (q['brightness'] + q['sharpness']) * 0.5,
                    'enc_len': enc_len,
                    'enc_norm': enc_norm,
                    'best_name': (best_match['name'] if best_match else None),
                    'top3_distances': (sorted(best_match.get('all_distances', []))[:3] if best_match else []),
                    'reason': reason
                })
        
        return recognized_faces

    def _assess_quality(self, image, face_location):
        """Assess face crop quality: brightness, sharpness, and relative area."""
        try:
            x, y, w, h = face_location
            H, W = image.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                return {'brightness': 0.0, 'sharpness': 0.0, 'rel_area': 0.0}
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            rel_area = (float(w) * float(h)) / max(1.0, float(W) * float(H))
            return {'brightness': brightness, 'sharpness': sharpness, 'rel_area': rel_area}
        except Exception:
            return {'brightness': 0.0, 'sharpness': 0.0, 'rel_area': 0.0}

    def _align_face(self, image, face_location):
        """Attempt to align face crop using eye detection; fallback to raw crop."""
        try:
            x, y, w, h = face_location
            H, W = image.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                return image[y:y+h, x:x+w]
            # Detect eyes for alignment
            try:
                eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            except Exception:
                eye_cascade = None
            if eye_cascade is None or eye_cascade.empty():
                return crop
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(12, 12))
            if len(eyes) >= 2:
                # Take two largest eyes
                eyes_sorted = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
                (ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2) = eyes_sorted
                p1 = np.array([ex1 + ew1 / 2.0, ey1 + eh1 / 2.0])
                p2 = np.array([ex2 + ew2 / 2.0, ey2 + eh2 / 2.0])
                dy, dx = p2[1] - p1[1], p2[0] - p1[0]
                angle = math.degrees(math.atan2(dy, dx))
                center = (crop.shape[1] // 2, crop.shape[0] // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                aligned = cv2.warpAffine(crop, M, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR)
                return aligned
            return crop
        except Exception:
            return image[y:y+h, x:x+w]
    
    def get_embeddings_and_boxes(self, pil_image):
        """Return embeddings and bounding boxes for all faces in a PIL image (compatible interface)"""
        try:
            import numpy as np
            import cv2
            # Convert PIL RGB to BGR numpy array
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
        except Exception as e:
            print(f"FaceNet adapter error in get_embeddings_and_boxes: {e}")
            return []
    
    def _preprocess_image(self, image):
        """Preprocess image (forward to underlying recognizer)"""
        return self.facenet_recognizer._preprocess_image(image)
    
    def _valid_face_box(self, w_box, h_box, w_img, h_img):
        """Validate face box (forward to underlying recognizer)"""
        return self.facenet_recognizer._is_valid_face(w_box, h_box, h_img, w_img)
    
    def _confirm_face_in_roi(self, image, x, y, w_box, h_box):
        """Confirm face in ROI (simplified for adapter)"""
        # For compatibility, we'll use a simplified version
        try:
            H, W = image.shape[:2]
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(W, int(x + w_box))
            y2 = min(H, int(y + h_box))
            
            if x2 <= x1 or y2 <= y1:
                return False
            
            # Basic size and boundary checks
            if w_box < self.min_box_size or h_box < self.min_box_size:
                return False
            
            # Check if face is too close to edges
            margin_w = max(2, int(0.005 * W))
            margin_h = max(2, int(0.005 * H))
            if x1 <= margin_w or y1 <= margin_h or x2 >= (W - margin_w) or y2 >= (H - margin_h):
                return False
            
            return True
        except Exception:
            return False
    
    def get_status(self):
        """Get current status (enhanced with FaceNet info)"""
        status = self.facenet_recognizer.get_status()
        status.update({
            'adapter_type': 'facenet',
            'registration_mode': self.registration_mode,
            'permissive_mode': self.permissive_mode,
            'debug_mode': self.debug_mode,
            'roi_confirm_enabled': self.roi_confirm_enabled,
            'facenet_model_loaded': status.get('facenet_available', False)
        })
        return status


# Replace the FixedFaceRecognizer class with our adapter
# This will be done by modifying the imports in the main application files
class FixedFaceRecognizer(FaceNetAdapter):
    """Alias for FaceNetAdapter to maintain backward compatibility"""
    pass


# Test function
if __name__ == "__main__":
    print("🧪 Testing FaceNet Adapter")
    print("=" * 50)
    
    # Initialize adapter
    adapter = FaceNetAdapter()
    
    # Test status
    status = adapter.get_status()
    print("Adapter status:")
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    # Test with a simple image
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test face detection
    faces = adapter.detect_faces(test_image)
    print(f"\nDetected {len(faces)} faces in test image")
    
    # Test recognition interface
    known_encodings = {
        'test_student': {
            'name': 'Test Student',
            'encodings': [np.zeros(128, dtype=np.float32).tolist()]  # Dummy encoding
        }
    }
    
    results = adapter.recognize_faces(test_image, known_encodings)
    print(f"Recognition results: {len(results)} faces recognized")
    
    print("\n✅ FaceNet Adapter test completed")