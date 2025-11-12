import cv2
import numpy as np
import sqlite3
import json
from collections import defaultdict
import face_recognition

class SimpleFaceRecognizer:
    def __init__(self):
        """Initialize a simple, reliable face recognizer"""
        # Switch to HOG-based detection via face_recognition; no Haar cascade
        self.face_cascade = None
        print("Face recognizer initialized: ✅ using dlib HOG via face_recognition")

    def detect_faces(self, image):
        """Face detection using dlib HOG via face_recognition"""
        try:
            # Convert BGR (OpenCV) to RGB for face_recognition
            if len(image.shape) == 3:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb = image
            # Detect faces; returns (top, right, bottom, left)
            locations = face_recognition.face_locations(rgb, model="hog")
            # Convert to (x, y, w, h)
            faces_xywh = []
            for (top, right, bottom, left) in locations:
                x, y = left, top
                w, h = right - left, bottom - top
                faces_xywh.append((x, y, w, h))
            return faces_xywh
        except Exception as e:
            print(f"Face detection error: {e}")
            return []

    def extract_face_encoding(self, image, face_location):
        """Extract 128-D face encoding using face_recognition"""
        try:
            x, y, w, h = face_location
            # Convert BGR to RGB
            if len(image.shape) == 3:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb = image
            # Convert to (top, right, bottom, left)
            top, right, bottom, left = y, x + w, y + h, x
            encodings = face_recognition.face_encodings(rgb, [(top, right, bottom, left)])
            if encodings:
                return np.array(encodings[0])
            return None
        except Exception as e:
            print(f"Encoding extraction error: {e}")
            return None

    def extract_encodings_for_registration(self, image):
        """Extract 128-D face encodings for registration"""
        try:
            # Basic image quality metrics retained
            quality_metrics = self.calculate_image_quality(image)
            quality_score = (quality_metrics['brightness'] + quality_metrics['sharpness'] + quality_metrics['min_face_size']) / 3
            faces = self.detect_faces(image)
            if not faces:
                return [], quality_score
            encodings = []
            for face_location in faces:
                encoding = self.extract_face_encoding(image, face_location)
                if encoding is not None:
                    encodings.append(encoding.tolist())
            return encodings, quality_score
        except Exception as e:
            print(f"Registration encoding error: {e}")
            return [], 0.0

    def recognize_faces_advanced(self, image, known_encodings_db):
        """Advanced face recognition using 128-D encodings and Euclidean distance"""
        try:
            faces = self.detect_faces(image)
            quality_metrics = self.calculate_image_quality(image)
            quality_score = (quality_metrics['brightness'] + quality_metrics['sharpness'] + quality_metrics['min_face_size']) / 3
            if not faces:
                return [], quality_score
            recognized_faces = []
            for face_location in faces:
                face_encoding = self.extract_face_encoding(image, face_location)
                if face_encoding is None:
                    continue
                best_match = None
                min_distance = float('inf')
                for student_id, student_data in known_encodings_db.items():
                    encs = student_data.get('encodings') or []
                    for stored_encoding in encs:
                        try:
                            stored_enc = np.array(stored_encoding)
                            if stored_enc.shape[0] != 128:
                                continue
                            distance = np.linalg.norm(face_encoding - stored_enc)
                            if distance < min_distance:
                                min_distance = distance
                                best_match = {
                                    'student_id': student_id,
                                    'name': student_data.get('name', student_id),
                                    'distance': min_distance
                                }
                        except Exception:
                            continue
                threshold = 0.6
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
                        'quality_score': quality_score
                    })
                else:
                    recognized_faces.append({
                        'student_id': None,
                        'name': 'Unknown',
                        'confidence': 0.0,
                        'distance': min_distance if best_match else float('inf'),
                        'threshold': threshold,
                        'bbox': face_location,
                        'quality_score': quality_score
                    })
            return recognized_faces, quality_score
        except Exception as e:
            print(f"Recognition error: {e}")
            return [], 0.0

    def calculate_image_quality(self, image):
        """Calculate basic image quality metrics"""
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Calculate brightness
            brightness = np.mean(gray)
            
            # Calculate sharpness using Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness = laplacian.var()
            
            # Detect faces to check size
            faces = self.detect_faces(image)
            min_face_size = 0
            if faces:
                for (x, y, w, h) in faces:
                    face_size = min(w, h)
                    if face_size > min_face_size:
                        min_face_size = face_size
            
            return {
                'brightness': brightness,
                'sharpness': sharpness,
                'min_face_size': min_face_size,
                'passes_quality': (80 <= brightness <= 180 and sharpness > 50 and min_face_size >= 50)
            }
        except Exception as e:
            print(f"Quality calculation error: {e}")
            return {'brightness': 0, 'sharpness': 0, 'min_face_size': 0, 'passes_quality': False}

    def extract_encodings_for_registration(self, image):
        """Extract face encodings for registration"""
        try:
            # Check basic image quality
            quality_metrics = self.calculate_image_quality(image)
            quality_score = (quality_metrics['brightness'] + quality_metrics['sharpness'] + quality_metrics['min_face_size']) / 3
            
            # Detect faces
            faces = self.detect_faces(image)
            
            if not faces:
                return [], quality_score
            
            encodings = []
            for face_location in faces:
                encoding = self.extract_face_encoding(image, face_location)
                if encoding is not None:
                    encodings.append(encoding.tolist())
            
            return encodings, quality_score
            
        except Exception as e:
            print(f"Registration encoding error: {e}")
            return [], 0.0

    def recognize_faces_advanced(self, image, known_encodings_db):
        """Advanced face recognition with improved matching"""
        try:
            # Detect faces
            faces = self.detect_faces(image)
            quality_metrics = self.calculate_image_quality(image)
            quality_score = (quality_metrics['brightness'] + quality_metrics['sharpness'] + quality_metrics['min_face_size']) / 3
            
            if not faces:
                return [], quality_score
            
            recognized_faces = []
            
            for face_location in faces:
                # Extract encoding
                face_encoding = self.extract_face_encoding(image, face_location)
                
                if face_encoding is None:
                    continue
                
                # Find best match
                best_match = None
                min_distance = float('inf')
                
                for student_id, student_data in known_encodings_db.items():
                    if not student_data.get('encodings'):
                        continue
                    
                    # Calculate distances to all stored encodings
                    distances = []
                    for stored_encoding in student_data['encodings']:
                        try:
                            # Ensure same length
                            stored_enc = np.array(stored_encoding)
                            min_len = min(len(face_encoding), len(stored_enc))
                            
                            face_enc_trimmed = face_encoding[:min_len]
                            stored_enc_trimmed = stored_enc[:min_len]
                            
                            # Use Euclidean distance
                            distance = np.linalg.norm(face_enc_trimmed - stored_enc_trimmed)
                            distances.append(distance)
                            
                        except Exception as e:
                            print(f"Distance calculation error: {e}")
                            continue
                    
                    if distances:
                        # Use minimum distance (best match)
                        min_student_distance = min(distances)
                        
                        if min_student_distance < min_distance:
                            min_distance = min_student_distance
                            best_match = {
                                'student_id': student_id,
                                'name': student_data['name'],
                                'distance': min_student_distance
                            }
                
                # Determine threshold (adjusted for the encoding type)
                threshold = 50.0  # Adjusted threshold for our custom features
                
                if best_match and min_distance < threshold:
                    # Calculate confidence
                    confidence = max(0.1, (1.0 - min_distance / threshold) * 100)
                    confidence = min(99.9, confidence)
                    
                    recognized_faces.append({
                        'student_id': best_match['student_id'],
                        'name': best_match['name'],
                        'confidence': confidence,
                        'distance': min_distance,
                        'threshold': threshold,
                        'bbox': face_location,
                        'quality_score': quality_score
                    })
                else:
                    # Unknown face
                    recognized_faces.append({
                        'student_id': None,
                        'name': 'Unknown',
                        'confidence': 0.0,
                        'distance': min_distance if best_match else float('inf'),
                        'threshold': threshold,
                        'bbox': face_location,
                        'quality_score': quality_score
                    })
            
            return recognized_faces, quality_score
            
        except Exception as e:
            print(f"Recognition error: {e}")
            return [], 0.0

def test_fixed_recognizer():
    """Test the fixed recognizer with actual data"""
    recognizer = SimpleFaceRecognizer()
    
    # Load student encodings from database
    try:
        conn = sqlite3.connect('attendance_enhanced.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT student_id, name, face_encodings FROM students WHERE face_encodings IS NOT NULL")
        rows = cursor.fetchall()
        
        known_encodings_db = {}
        for student_id, name, face_encodings_json in rows:
            try:
                encodings = json.loads(face_encodings_json)
                known_encodings_db[student_id] = {
                    'name': name,
                    'encodings': encodings
                }
                print(f"Loaded {len(encodings)} encodings for {name}")
            except Exception as e:
                print(f"Error loading encodings for {name}: {e}")
        
        conn.close()
        
        if not known_encodings_db:
            print("No student encodings found in database")
            return
        
        # Test with stored photos
        import os
        photos_dir = "student_photos"
        if os.path.exists(photos_dir):
            for filename in os.listdir(photos_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    photo_path = os.path.join(photos_dir, filename)
                    try:
                        image = cv2.imread(photo_path)
                        if image is not None:
                            print(f"\nTesting with {filename}:")
                            
                            # Test recognition
                            results, quality = recognizer.recognize_faces_advanced(image, known_encodings_db)
                            
                            print(f"Quality score: {quality:.2f}")
                            for result in results:
                                print(f"  - {result['name']}: {result['confidence']:.1f}% confidence (distance: {result['distance']:.2f})")
                    except Exception as e:
                        print(f"Error testing {filename}: {e}")
        else:
            print("No student_photos directory found")
            
    except Exception as e:
        print(f"Database error: {e}")

if __name__ == "__main__":
    test_fixed_recognizer()