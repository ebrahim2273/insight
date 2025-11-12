"""
Smooth, high-FPS Attendance Camera with Enhanced Face Tracking
- Dedicated capture thread for non-blocking camera I/O
- Lightweight detection (OpenCV DNN SSD) at a low stride
- MOSSE/KCF trackers update every frame for fluid boxes
- Motion-aware gating to avoid heavy work during movement
- Background recognition with caching and cooldowns
- Enhanced: Dynamic face tracking boxes with real-time status
"""

import os
import cv2
import time
import json
import threading
import sqlite3
import numpy as np
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'attendance.db')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FACE_DATA_DIR = os.path.join(BASE_DIR, 'face_data')


def now_str():
    return datetime.now().strftime('%H:%M:%S')


class AttendanceDB:
    def __init__(self, db_path=DB_PATH, class_id=35):
        self.db_path = db_path
        self.class_id = class_id
        # Do not force a schema here; load whatever exists
        self.known = self._load_known()

    def _load_known(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        known = {}
        try:
            # Prefer 'face_encodings' (plural) column used by the web app
            c.execute('SELECT student_id, name, face_encodings FROM students')
            rows = c.fetchall()
            for sid, name, enc_json in rows:
                if enc_json:
                    try:
                        arrs = [np.array(v, dtype=np.float32) for v in json.loads(enc_json)]
                        known[sid] = {'name': name, 'encodings': arrs}
                    except Exception:
                        pass
        except sqlite3.OperationalError:
            # Fallback to legacy 'face_encoding' (singular) if present
            try:
                c.execute('SELECT student_id, name, face_encoding FROM students')
                rows = c.fetchall()
                for sid, name, enc_json in rows:
                    if enc_json:
                        try:
                            arrs = [np.array(v, dtype=np.float32) for v in json.loads(enc_json)]
                            known[sid] = {'name': name, 'encodings': arrs}
                        except Exception:
                            pass
            except Exception:
                pass
        conn.close()

        # Supplement with encodings from face_data folder if present
        try:
            import face_recognition  # use if available
            if os.path.isdir(FACE_DATA_DIR):
                for sid in os.listdir(FACE_DATA_DIR):
                    sid_path = os.path.join(FACE_DATA_DIR, sid)
                    if not os.path.isdir(sid_path):
                        continue
                    if sid not in known:
                        known[sid] = {'name': sid, 'encodings': []}
                    # Only add a few encodings per student to keep memory low
                    added = 0
                    for fname in os.listdir(sid_path):
                        if added >= 3:
                            break
                        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                            continue
                        img_path = os.path.join(sid_path, fname)
                        try:
                            img = face_recognition.load_image_file(img_path)
                            boxes = face_recognition.face_locations(img, model='hog')
                            if not boxes:
                                continue
                            encs = face_recognition.face_encodings(img, boxes)
                            if not encs:
                                continue
                            known[sid]['encodings'].append(np.array(encs[0], dtype=np.float32))
                            added += 1
                        except Exception:
                            continue
        except Exception:
            # face_recognition may not be installed; skip folder scan silently
            pass
        print(f"✓ Loaded {len(known)} students from DB")
        return known

    def mark_attendance(self, student_id, name):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        now = datetime.now()
        # Detect attendance schema
        try:
            c.execute('PRAGMA table_info(attendance)')
            cols = [row[1] for row in c.fetchall()]
        except Exception:
            cols = []
        try:
            if 'session_id' in cols and 'status' in cols and 'date' in cols and 'time' in cols:
                c.execute('INSERT INTO attendance (student_id, date, time, status, session_id) VALUES (?, ?, ?, ?, ?)',
                          (student_id, now.date(), now.time(), 'present', 'camera_app'))
            else:
                c.execute('INSERT INTO attendance (student_id, date, time, status) VALUES (?, ?, ?, ?)',
                          (student_id, now.date(), now.time(), 'present'))
            conn.commit()
        except Exception:
            pass
        conn.close()
        print(f"✓ Attendance marked: {name} ({student_id}) at {now_str()}")


class DNNFaceDetector:
    def __init__(self):
        self.net = None
        proto = os.path.join(MODELS_DIR, 'deploy.prototxt')
        model = os.path.join(MODELS_DIR, 'res10_300x300_ssd_iter_140000_fp16.caffemodel')
        if os.path.exists(proto) and os.path.exists(model):
            try:
                self.net = cv2.dnn.readNetFromCaffe(proto, model)
                print('✓ OpenCV DNN SSD loaded')
            except Exception as e:
                print('DNN load failed:', e)
        # Optional eye verifier to reduce false positives
        self.eye_cascade = None
        self.smile_cascade = None
        try:
            eye_path = os.path.join(cv2.data.haarcascades, 'haarcascade_eye.xml')
            if os.path.exists(eye_path):
                ec = cv2.CascadeClassifier(eye_path)
                if not ec.empty():
                    self.eye_cascade = ec
            smile_path = os.path.join(cv2.data.haarcascades, 'haarcascade_smile.xml')
            if os.path.exists(smile_path):
                sc = cv2.CascadeClassifier(smile_path)
                if not sc.empty():
                    self.smile_cascade = sc
        except Exception:
            self.eye_cascade = None
            self.smile_cascade = None

    def detect(self, frame_bgr, conf_thresh=0.85, verify=True):
        if self.net is None:
            return []
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
        self.net.setInput(blob)
        detections = self.net.forward()
        boxes = []
        min_area = 0.006 * (w * h) if verify else 0.004 * (w * h)
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf >= conf_thresh:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1 = max(0, x1); y1 = max(0, y1); x2 = min(w-1, x2); y2 = min(h-1, y2)
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                if area < min_area:
                    continue
                ar = (bw / float(bh)) if bh > 0 else 0.0
                if ar < (0.75 if verify else 0.70) or ar > (1.33 if verify else 1.40):
                    continue
                if verify:
                    # Verify facial components (eyes, optionally mouth) to reduce false positives
                    roi = frame_bgr[y1:y2, x1:x2]
                    if roi.size > 0:
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        if self.eye_cascade is not None:
                            eyes = self.eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, flags=cv2.CASCADE_SCALE_IMAGE, minSize=(14, 14))
                            # Require two eyes with reasonable geometry (top half and separated)
                            if len(eyes) < 2:
                                continue
                            # Check eye positions
                            eye_centers = []
                            for (ex, ey, ew, eh) in eyes:
                                eye_centers.append((ex + ew / 2.0, ey + eh / 2.0))
                            # Pick two most separated eyes
                            max_sep = 0.0
                            left_c, right_c = None, None
                            for i in range(len(eye_centers)):
                                for j in range(i + 1, len(eye_centers)):
                                    dx = abs(eye_centers[i][0] - eye_centers[j][0])
                                    dy = abs(eye_centers[i][1] - eye_centers[j][1])
                                    sep = (dx**2 + dy**2) ** 0.5
                                    if sep > max_sep:
                                        max_sep = sep
                                        left_c, right_c = eye_centers[i], eye_centers[j]
                            # Separation relative to face width
                            if max_sep < 0.18 * bw or max_sep > 0.65 * bw:
                                continue
                            # Both eyes should be in the upper half of the face
                            if not (left_c and right_c):
                                continue
                            if left_c[1] > 0.6 * bh or right_c[1] > 0.6 * bh:
                                continue
                        if self.smile_cascade is not None:
                            # Optional: expect mouth/smile region in lower half; reject if none
                            lower = gray[int(0.55 * bh):bh, :]
                            smiles = self.smile_cascade.detectMultiScale(lower, scaleFactor=1.2, minNeighbors=35, flags=cv2.CASCADE_SCALE_IMAGE, minSize=(18, 18))
                            if len(smiles) == 0:
                                continue
                boxes.append((x1, y1, bw, bh, float(conf)))
        return boxes


def create_tracker():
    # Prefer CSRT for robustness, fallback to KCF, then MOSSE
    tracker = None
    # Try modern API
    for create in (
        getattr(cv2, 'TrackerCSRT_create', None),
        getattr(getattr(cv2, 'legacy', object()), 'TrackerCSRT_create', None),
        getattr(getattr(cv2, 'legacy', object()), 'TrackerKCF_create', None),
        getattr(getattr(cv2, 'legacy', object()), 'TrackerMOSSE_create', None),
    ):
        if create is None:
            continue
        try:
            tracker = create()
            if tracker is not None:
                break
        except Exception:
            continue
    return tracker


class TrackerManager:
    def __init__(self):
        self.tracks = {}  # tid -> {tracker, bbox, last_seen, stable_frames, name, sid, conf, status}
        self._next_id = 1
        # Make smoothing responsive so boxes stick closely
        self.smooth_alpha_pos = 0.65  # Lower alpha -> more weight to new position
        self.smooth_alpha_size = 0.75  # Faster size response to face scale changes
        self.drop_after_sec = 1.2  # Grace period for occlusions
        # Debounce candidates to avoid ephemeral false positives spawning tracks
        self.candidates = []  # list of {bbox, conf, hits, last_seen}

    def _new_id(self):
        tid = self._next_id
        self._next_id += 1
        return tid
    
    def _smooth_bbox(self, old_bbox, new_bbox, is_stable=False):
        """Apply exponential moving average to smooth bbox changes with separate position/size smoothing"""
        if old_bbox is None:
            return new_bbox
        
        ox, oy, ow, oh = old_bbox
        nx, ny, nw, nh = new_bbox
        
        # Compute IoU between old and new to adapt smoothing
        def _iou(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            x1 = max(ax, bx)
            y1 = max(ay, by)
            x2 = min(ax + aw, bx + bw)
            y2 = min(ay + ah, by + bh)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = aw * ah + bw * bh - inter
            return inter / union if union > 0 else 0.0
        iou_val = _iou(old_bbox, new_bbox)

        # Adaptive smoothing:
        # - If detection agrees well (high IoU), trust it more (low alpha)
        # - For stable tracks, trust new measurements more than unstable
        if iou_val >= 0.6:
            alpha_pos = 0.35
            alpha_size = 0.5
        else:
            alpha_pos = 0.55 if is_stable else self.smooth_alpha_pos
            alpha_size = 0.65 if is_stable else self.smooth_alpha_size
        
        # Smooth position (less aggressive)
        sx = int(ox * alpha_pos + nx * (1 - alpha_pos))
        sy = int(oy * alpha_pos + ny * (1 - alpha_pos))
        
        # Smooth size (more aggressive to prevent flickering)
        sw = int(ow * alpha_size + nw * (1 - alpha_size))
        sh = int(oh * alpha_size + nh * (1 - alpha_size))
        
        # Allow quicker resize: clamp to ±40% change per frame
        max_size_change = 0.4
        sw = max(int(ow * (1 - max_size_change)), min(int(ow * (1 + max_size_change)), sw))
        sh = max(int(oh * (1 - max_size_change)), min(int(oh * (1 + max_size_change)), sh))
        
        # Ensure minimum size
        sw = max(30, sw)
        sh = max(30, sh)
        
        return (sx, sy, sw, sh)

    def add_or_update_from_detections(self, frame, det_boxes, iou_thr=0.25):
        now = time.time()
        # Prune stale candidates (older than 1.0s)
        self.candidates = [c for c in self.candidates if now - c['last_seen'] < 1.0]
        def iou(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            x1 = max(ax, bx)
            y1 = max(ay, by)
            x2 = min(ax + aw, bx + bw)
            y2 = min(ay + ah, by + bh)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = aw * ah + bw * bh - inter
            return inter / union if union > 0 else 0.0

        # Non-maximum suppression to avoid duplicate detections
        def nms(boxes, nms_iou=0.4):
            if not boxes:
                return []
            # boxes: (x,y,w,h,conf)
            boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
            kept = []
            while boxes:
                current = boxes.pop(0)
                kept.append(current)
                filtered = []
                for b in boxes:
                    if iou(current[:4], b[:4]) < nms_iou:
                        filtered.append(b)
                boxes = filtered
            return kept

        det_boxes = nms(det_boxes)

        # Build all IoU pairs and greedily match highest IoU first
        track_ids = list(self.tracks.keys())
        pairs = []  # (iou, tid, j)
        for tid in track_ids:
            tb = self.tracks[tid]['bbox']
            for j, det in enumerate(det_boxes):
                db = det[:4]
                pairs.append((iou(tb, db), tid, j))
        pairs.sort(reverse=True, key=lambda x: x[0])
        matched_tracks = set()
        matched_dets = set()
        for iou_val, tid, j in pairs:
            if iou_val < iou_thr:
                break
            if tid in matched_tracks or j in matched_dets:
                continue
            t = self.tracks[tid]
            db = det_boxes[j][:4]
            is_stable = t['stable_frames'] > 10
            smooth_bbox = self._smooth_bbox(t.get('bbox'), db, is_stable)
            t['bbox'] = smooth_bbox
            t['last_seen'] = time.time()
            t['stable_frames'] += 1
            t['missed'] = 0
            # If tracker drifted (low IoU with detection), reinitialize to snap to face
            if iou_val < 0.6 and t.get('tracker') is not None:
                x, y, w, h = db
                try:
                    t['tracker'].init(frame, (x, y, w, h))
                except Exception:
                    pass
            matched_tracks.add(tid)
            matched_dets.add(j)

        # Unmatched detections -> update candidates; create tracks only when persistent
        for j, det in enumerate(det_boxes):
            if j in matched_dets:
                continue
            x, y, w, h, conf = det
            # Update/insert candidate
            matched_c = None
            for c in self.candidates:
                if iou(c['bbox'], (x, y, w, h)) >= 0.5:
                    matched_c = c
                    break
            if matched_c:
                matched_c['hits'] += 1
                matched_c['bbox'] = (x, y, w, h)
                matched_c['conf'] = conf
                matched_c['last_seen'] = now
            else:
                self.candidates.append({'bbox': (x, y, w, h), 'conf': conf, 'hits': 1, 'last_seen': now})

            # Promote to track only when candidate is persistent across detections
            promote = matched_c if matched_c else self.candidates[-1]
            if promote['hits'] >= 2:
                # Skip if overlaps an existing track strongly (avoid duplicate boxes)
                overlaps_existing = False
                for tid, t in self.tracks.items():
                    if iou(t['bbox'], promote['bbox']) >= 0.5:
                        overlaps_existing = True
                        break
                if overlaps_existing:
                    continue
                tr = create_tracker()
                if tr is None:
                    continue
                px, py, pw, ph = promote['bbox']
                tr.init(frame, (px, py, pw, ph))
                tid = self._new_id()
                self.tracks[tid] = {
                    'tracker': tr,
                    'bbox': (px, py, pw, ph),
                    'last_seen': time.time(),
                    'stable_frames': 0,
                    'name': None,
                    'sid': None,
                    'conf': promote['conf'],
                    'last_recog_try': 0.0,
                    'status': 'detecting',  # detecting -> processing -> recognized/unknown
                    'missed': 0
                }
                # Remove candidate after promotion
                try:
                    self.candidates.remove(promote)
                except ValueError:
                    pass

    def update(self, frame):
        """Update trackers with smoothing and occlusion grace to prevent duplicate creation"""
        for tid, t in list(self.tracks.items()):
            tracker = t.get('tracker')
            if tracker is None:
                # No tracker available, remove immediately
                del self.tracks[tid]
                continue
            
            ok, box = tracker.update(frame)
            if ok:
                x, y, w, h = [int(v) for v in box]
                new_bbox = (x, y, w, h)
                # Apply stronger smoothing to tracker updates (they tend to be noisier)
                is_stable = t['stable_frames'] > 10
                smooth_bbox = self._smooth_bbox(t.get('bbox'), new_bbox, is_stable)
                t['bbox'] = smooth_bbox
                t['last_seen'] = time.time()
                t['stable_frames'] += 1
                t['missed'] = 0
            else:
                # Tracker failed - allow brief grace for occlusion, let detection re-associate
                t['missed'] = t.get('missed', 0) + 1
                # Do not update bbox; rely on detections to snap back
                # If missed too long, drop
                if t['missed'] > 10:
                    del self.tracks[tid]
                    continue
            
            # Remove stale tracks after grace period
            if time.time() - t['last_seen'] > self.drop_after_sec:
                del self.tracks[tid]


class RecognitionWorker(threading.Thread):
    def __init__(self, known, results_map):
        super().__init__(daemon=True)
        self.known = known  # sid -> {name, encodings}
        self.results_map = results_map  # tid -> {sid, name, conf}
        self.jobs = []
        self.lock = threading.Lock()
        self.stop_flag = False
        # Lazy import to avoid blocking UI startup
        self.fr = None

    def run(self):
        try:
            import face_recognition
            self.fr = face_recognition
        except Exception:
            self.fr = None
            print('face_recognition not available; recognition disabled')
        while not self.stop_flag:
            job = None
            with self.lock:
                if self.jobs:
                    job = self.jobs.pop(0)
            if job is None:
                time.sleep(0.01)
                continue
            tid, crop_bgr = job
            if self.fr is None:
                continue
            try:
                rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                boxes = self.fr.face_locations(rgb, model='hog')
                if not boxes:
                    continue
                encs = self.fr.face_encodings(rgb, boxes)
                if not encs:
                    continue
                enc = encs[0]
                # Match to known
                best_sid, best_name, best_dist = None, None, 1e9
                for sid, data in self.known.items():
                    for kenc in data['encodings']:
                        d = float(self.fr.face_distance([kenc], enc)[0])
                        if d < best_dist:
                            best_dist = d
                            best_sid = sid
                            best_name = data['name']
                if best_sid is not None and best_dist < 0.5:
                    self.results_map[tid] = {
                        'sid': best_sid,
                        'name': best_name,
                        'conf': (1.0 - best_dist) * 100.0
                    }
                else:
                    # Mark as unknown
                    self.results_map[tid] = {
                        'sid': None,
                        'name': 'Unknown',
                        'conf': 0.0
                    }
            except Exception:
                pass

    def submit(self, tid, crop_bgr):
        with self.lock:
            # Keep queue small to avoid lag
            if len(self.jobs) < 4:
                self.jobs.append((tid, crop_bgr))


class AttendanceCamera:
    def __init__(self, class_id=35):
        self.class_id = class_id
        self.db = AttendanceDB(DB_PATH, class_id)
        self.detector = DNNFaceDetector()
        self.trackers = TrackerManager()
        self.recog_results = {}
        self.recog = RecognitionWorker(self.db.known, self.recog_results)
        self.recog.start()

        # Capture thread
        self.cap = None
        self.cap_thread = None
        self.latest_frame = None
        self.latest_ts = 0.0
        self.cap_stop = False

        # Performance knobs
        self.target_fps = 30
        self.detect_stride = 2  # Detect more often so boxes snap back quickly
        self.motion_threshold = 14.0
        self.prev_small_gray = None
        self.frame_index = 0
        self.marked_today = set()
        
        # Results caching to prevent flickering
        self.last_results = []  # Cache results between detections
        
        # Cleanup orphaned recognition results periodically
        self.last_cleanup = time.time()

        # Adaptive detection strictness
        self.strict_mode = True
        self.no_detect_frames = 0
        self.strict_fail_limit = 12   # frames without detection -> switch to lenient
        self.lenient_recover_frames = 80  # detected stable frames -> switch back to strict
        self.detected_stable_frames = 0

        # Simple logging to file for organized diagnostics
        self.log_path = os.path.join(BASE_DIR, 'logs', 'camera_app_launch.log')
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        except Exception:
            pass

    def _log(self, msg):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f"[{ts}] {msg}\n"
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(line)
        except Exception:
            pass
        print(msg)

    def _open_camera(self):
        # Try DSHOW first for better latency on Windows
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            for i in range(1, 4):
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    break
        if not self.cap.isOpened():
            raise RuntimeError('No camera found')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._log('✓ Camera opened')

    def _capture_loop(self):
        while not self.cap_stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            # Mirror horizontally for natural, selfie-style view
            frame = cv2.flip(frame, 1)
            self.latest_frame = frame
            self.latest_ts = time.time()

    def start(self):
        self._open_camera()
        self.cap_stop = False
        self.cap_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.cap_thread.start()
        print('✓ Capture thread started')

    def _motion_score(self, frame):
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.prev_small_gray is None:
            self.prev_small_gray = gray
            return 0.0
        diff = cv2.absdiff(gray, self.prev_small_gray)
        self.prev_small_gray = gray
        return float(np.mean(diff))

    def _draw_overlay(self, frame, fps):
        # Background panel for stats
        cv2.rectangle(frame, (5, 5), (380, 105), (0, 0, 0), -1)
        cv2.rectangle(frame, (5, 5), (380, 105), (255, 255, 255), 2)

        cv2.putText(frame, f'FPS: {fps:.1f}', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Students Loaded: {len(self.db.known)}', (15, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f'Attendance Marked: {len(self.marked_today)}', (180, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        mode = 'Strict' if self.strict_mode else 'Lenient'
        cv2.putText(frame, f'Mode: {mode}', (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f'Tracks: {len(self.trackers.tracks)}', (180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    def _draw_tracks(self, frame):
        """Enhanced face tracking with dynamic status boxes"""
        for tid, t in list(self.trackers.tracks.items()):
            x, y, w, h = t['bbox']
            
            # Ensure bbox is within frame boundaries
            h_frame, w_frame = frame.shape[:2]
            x = max(0, min(x, w_frame - 1))
            y = max(0, min(y, h_frame - 1))
            w = max(10, min(w, w_frame - x))
            h = max(10, min(h, h_frame - y))

            # Refine box to be a square roughly between forehead and jaws
            # Use central 80% vertical span (exclude hairline and neck)
            top = y + int(0.10 * h)
            span = int(0.80 * h)
            cx = x + w // 2
            cy = top + span // 2
            side = min(w, span)
            x = max(0, cx - side // 2)
            y = max(0, cy - side // 2)
            w = side
            h = side
            
            status = t.get('status', 'detecting')
            name = t.get('name')
            conf = t.get('conf', 0)
            
            # Skip "processing" status - show detecting until we have a result
            if status == 'processing':
                status = 'detecting'
            
            # Determine color and label with only two statuses: student's name or 'Unknown'
            if name and name != 'Unknown':
                color = (0, 255, 0)  # Green - recognized
                label = f"{name}"  # Only student's name
                box_thickness = 2  # Softer thickness
            else:
                color = (0, 0, 255)  # Red - unknown
                label = 'Unknown'  # Simplified label for all non-recognized
                box_thickness = 2
            
            # Draw main bounding box with smooth corners and anti-aliasing
            self._draw_rounded_rectangle(frame, x, y, x + w, y + h, color, box_thickness)
            
            # Draw corner markers for emphasis (with smoother lines)
            corner_len = min(16, w // 6)
            # Top-left
            cv2.line(frame, (x, y), (x + corner_len, y), color, box_thickness + 1, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + corner_len), color, box_thickness + 1, cv2.LINE_AA)
            # Top-right
            cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, box_thickness + 1, cv2.LINE_AA)
            cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, box_thickness + 1, cv2.LINE_AA)
            # Bottom-left
            cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, box_thickness + 1, cv2.LINE_AA)
            cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, box_thickness + 1, cv2.LINE_AA)
            # Bottom-right
            cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, box_thickness + 1, cv2.LINE_AA)
            cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, box_thickness + 1, cv2.LINE_AA)
            
            # Draw label with background
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            label_y = y - 10 if y > 35 else y + h + 25
            
            # Label background with slight transparency effect
            cv2.rectangle(frame, (x, label_y - label_h - 10), 
                         (x + label_w + 10, label_y + 5), color, -1)
            cv2.rectangle(frame, (x, label_y - label_h - 10), 
                         (x + label_w + 10, label_y + 5), (255, 255, 255), 1)
            
            # Label text
            cv2.putText(frame, label, (x + 5, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            # Confidence bar removed to keep only two statuses visible
    
    def _draw_rounded_rectangle(self, img, x1, y1, x2, y2, color, thickness):
        """Draw rectangle with slightly rounded appearance"""
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    
    def _draw_confidence_bar(self, frame, x, y, w, confidence):
        """Draw confidence percentage bar above the face box"""
        bar_height = 8
        bar_y = y - 35
        if bar_y < 15:
            bar_y = y + 5
        
        # Background bar
        cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + bar_height), (50, 50, 50), -1)
        
        # Confidence fill (color gradient based on confidence)
        fill_width = int((confidence / 100.0) * w)
        if confidence >= 85:
            bar_color = (0, 255, 0)  # Green
        elif confidence >= 70:
            bar_color = (0, 255, 255)  # Yellow
        else:
            bar_color = (0, 165, 255)  # Orange
        
        cv2.rectangle(frame, (x, bar_y), (x + fill_width, bar_y + bar_height), bar_color, -1)
        
        # Border
        cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + bar_height), (255, 255, 255), 1)

    def _schedule_recognition(self, frame):
        # Recognize only when track is stable and not attempted recently
        for tid, t in list(self.trackers.tracks.items()):
            # Skip if already has a result (recognized or unknown)
            if t.get('name'):
                continue
            # Wait for track to be stable before recognition
            if t['stable_frames'] < 5:
                continue
            # Don't retry too frequently
            if time.time() - t['last_recog_try'] < 1.5:
                continue
            
            # Mark that we're trying recognition (but don't change visible status)
            x, y, w, h = t['bbox']
            x0 = max(0, x - int(0.1 * w))
            y0 = max(0, y - int(0.1 * h))
            x1 = min(frame.shape[1], x + w + int(0.1 * w))
            y1 = min(frame.shape[0], y + h + int(0.1 * h))
            crop = frame[y0:y1, x0:x1].copy()
            t['last_recog_try'] = time.time()
            self.recog.submit(tid, crop)

        # Consume recognition results
        for tid, res in list(self.recog_results.items()):
            t = self.trackers.tracks.get(tid)
            if not t:
                del self.recog_results[tid]
                continue
            
            # Set the result
            t['sid'] = res['sid']
            t['name'] = res['name']
            t['conf'] = res['conf']
            t['status'] = 'recognized' if res['sid'] else 'unknown'
            
            # Mark attendance if recognized with high confidence
            if t['sid'] and t['conf'] >= 80.0 and t['sid'] not in self.marked_today:
                self.db.mark_attendance(t['sid'], t['name'])
                self.marked_today.add(t['sid'])
            
            # Remove from results map after consuming
            del self.recog_results[tid]

    def run(self):
        self.start()
        window = 'Attendance Camera - Press Q to quit | R to reload students'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 960, 720)
        last = time.time()

        print("\n" + "="*60)
        print("ATTENDANCE CAMERA ACTIVE")
        print("="*60)
        print("Controls:")
        print("  Q/ESC - Quit application")
        print("  R - Reload student database")
        print("="*60 + "\n")

        try:
            while True:
                frame = self.latest_frame
                if frame is None:
                    time.sleep(0.01)
                    continue

                self.frame_index += 1

                # Update trackers every frame for smooth boxes
                self.trackers.update(frame)
                
                # Cleanup orphaned recognition results every 5 seconds
                if time.time() - self.last_cleanup > 5.0:
                    # Remove results for tracks that no longer exist
                    active_tids = set(self.trackers.tracks.keys())
                    for tid in list(self.recog_results.keys()):
                        if tid not in active_tids:
                            del self.recog_results[tid]
                    self.last_cleanup = time.time()

                # Motion-aware gating for heavy work
                mscore = self._motion_score(frame)

                # Low-stride detection; always try if we have no active tracks
                should_detect = (self.frame_index % self.detect_stride == 0) and (mscore < self.motion_threshold or not self.trackers.tracks)
                if should_detect:
                    # Downscale for faster detection
                    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                    if self.strict_mode:
                        dets = self.detector.detect(small, conf_thresh=0.88, verify=True)
                    else:
                        # Lenient mode: allow bootstrap without facial component verification
                        dets = self.detector.detect(small, conf_thresh=0.75, verify=False)
                    # Scale boxes back
                    scaled = []
                    for (x, y, w, h, conf) in dets:
                        scaled.append((int(x * 2), int(y * 2), int(w * 2), int(h * 2), conf))
                    
                    # Only update trackers if we have reliable detections
                    if scaled:
                        self.trackers.add_or_update_from_detections(frame, scaled)
                        # Reset miss counter and accumulate stability to recover strict mode
                        self.no_detect_frames = 0
                        self.detected_stable_frames += 1
                        if not self.strict_mode and self.detected_stable_frames >= self.lenient_recover_frames:
                            self.strict_mode = True
                            self.detected_stable_frames = 0
                            self._log("Detection mode: strict (auto-recovered)")
                    else:
                        # Increment miss counter; if too many misses in strict, relax to lenient
                        self.no_detect_frames += 1
                        if self.strict_mode and self.no_detect_frames >= self.strict_fail_limit:
                            self.strict_mode = False
                            self.detected_stable_frames = 0
                            self.no_detect_frames = 0
                            self._log("Detection mode: lenient (no detections recently; still conservative)")

                # Recognition in background for stable tracks
                if mscore < self.motion_threshold:
                    self._schedule_recognition(frame)

                # FPS
                now = time.time()
                fps = 1.0 / max(1e-6, (now - last))
                last = now

                # Draw enhanced tracking boxes
                self._draw_tracks(frame)
                
                # Draw overlay stats
                self._draw_overlay(frame, fps)

                cv2.imshow(window, frame)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q') or k == 27:
                    break
                elif k == ord('r'):
                    print("Reloading student database...")
                    self.db = AttendanceDB(DB_PATH, self.class_id)
                    self.recog.known = self.db.known
                    print(f"✓ Reloaded {len(self.db.known)} students")

        finally:
            self.cap_stop = True
            try:
                if self.cap:
                    self.cap.release()
            except Exception:
                pass
            cv2.destroyAllWindows()
            self.recog.stop_flag = True
            print('\n✓ Camera stopped')


if __name__ == '__main__':
    cam = AttendanceCamera(class_id=35)
    cam.run()