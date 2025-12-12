#!/usr/bin/env python3
"""
Lane violation detector GUI (PyQt5) using an ONNX model.
Behavior:
- Tracks objects (IoU-based) and captures when a tracked vehicle LEAVES an ROI.
- Immediately marks a track as red (VIOLATION) when it is inside the wrong ROI.
- After a track (violation or not) leaves ROI and the track had ever been inside ROI,
  the track is removed from tracker immediately. If it's a violation, it's captured before removal.
- Saves one image per violating track to violations/ and updates GUI with latest per lane.
"""
import sys
import time
import argparse
import os
from datetime import datetime
from collections import deque

import numpy as np
import cv2
import onnxruntime as ort
from PyQt5 import QtCore, QtGui, QtWidgets

# ---- CONFIG ----
CLASS_NAMES = ['motor', 'car', 'bus', 'truck', 'bicycle']
MOTOR_CLASSES = {'motor', 'bicycle'}
CAR_CLASSES = {'car', 'bus', 'truck'}

# ROI polygons (given). Coordinates in original video frame coordinates.
ROI_CAR   = [(480, 235), (785, 235), (850, 355), (390, 355)]
ROI_MOTOR = [(787, 235), (1340, 235), (1650, 355), (852, 355)]

# Model input size (from inspect): width=736, height=416
MODEL_INPUT_W = 736
MODEL_INPUT_H = 416

CONF_THRESH = 0.30
NMS_IOU_THRESH = 0.45

HISTORY_CAP = 10

# Tracker params
IOU_MATCH_THRESH = 0.3
MAX_MISSED_FRAMES = 30

# Output folder
VIOLATIONS_DIR = "violations"
os.makedirs(VIOLATIONS_DIR, exist_ok=True)
# ----------------

def point_in_poly(point, poly):
    if point is None:
        return False
    p = (int(point[0]), int(point[1]))
    contour = np.array(poly, dtype=np.int32)
    return cv2.pointPolygonTest(contour, p, measureDist=False) >= 0

def xywh_to_xyxy(x, y, w, h):
    x1 = x - w/2
    y1 = y - h/2
    x2 = x + w/2
    y2 = y + h/2
    return [x1, y1, x2, y2]

def compute_iou(boxA, boxB):
    # boxes are [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1)
    interH = max(0, yB - yA + 1)
    interArea = interW * interH
    boxAArea = max(0, (boxA[2] - boxA[0] + 1)) * max(0, (boxA[3] - boxA[1] + 1))
    boxBArea = max(0, (boxB[2] - boxB[0] + 1)) * max(0, (boxB[3] - boxB[1] + 1))
    denom = float(boxAArea + boxBArea - interArea)
    if denom <= 0:
        return 0.0
    return interArea / denom

def nms_numpy(boxes, scores, iou_thresh):
    """
    boxes: list of [x1,y1,x2,y2]
    scores: list of floats
    return indices kept
    """
    if len(boxes) == 0:
        return []
    b = np.array(boxes, dtype=np.float32)
    x1 = b[:,0]; y1 = b[:,1]; x2 = b[:,2]; y2 = b[:,3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep

class SimpleTracker:
    """
    IoU-based tracker:
    - assigns incremental ids
    - matches detections to existing tracks by IoU (and class)
    - keeps prev_box, ever_in_roi and captured flags
    """
    def __init__(self, iou_thresh=IOU_MATCH_THRESH, max_missed=MAX_MISSED_FRAMES):
        self.next_id = 1
        self.tracks = {}  # id -> track dict
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed

    def update(self, detections, frame_id):
        """
        detections: list of dict {'box':[x1,y1,x2,y2], 'score':..., 'class_id':..., 'centroid':(x,y), 'in_roi':bool}
        returns list of track dicts
        """
        det_matched = [False] * len(detections)

        # match existing tracks
        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            track = self.tracks.get(tid)
            if track is None:
                continue
            best_iou = 0.0
            best_j = -1
            for j, det in enumerate(detections):
                if det_matched[j]:
                    continue
                if det['class_id'] != track['class_id']:
                    continue
                iou = compute_iou(track['box'], det['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j != -1 and best_iou >= self.iou_thresh:
                det = detections[best_j]
                track['prev_box'] = track['box'].copy()
                track['box'] = det['box']
                track['score'] = det['score']
                track['last_seen'] = frame_id
                track['age'] += 1
                det_matched[best_j] = True
                # update ever_in_roi if this detection is inside ROI
                if det.get('in_roi', False):
                    track['ever_in_roi'] = True
            else:
                track['missed'] = frame_id - track['last_seen']

        # create new tracks from unmatched detections
        for j, det in enumerate(detections):
            if det_matched[j]:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                'id': tid,
                'box': det['box'],
                'prev_box': det['box'].copy(),
                'score': det['score'],
                'class_id': det['class_id'],
                'first_seen': frame_id,
                'last_seen': frame_id,
                'age': 1,
                'missed': 0,
                'captured': False,
                'ever_in_roi': bool(det.get('in_roi', False))
            }

        # remove stale tracks
        to_del = []
        for tid, track in list(self.tracks.items()):
            if frame_id - track['last_seen'] > self.max_missed:
                to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        return list(self.tracks.values())

# ONNX detector (parser for your model)
class ONNXDetector:
    def __init__(self, model_path, input_size=(MODEL_INPUT_W, MODEL_INPUT_H)):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size  # (w,h)
        self.output_names = [o.name for o in self.session.get_outputs()]

    def preprocess(self, frame_bgr):
        # BGR->RGB, resize to model input (w,h), normalize [0,1], NCHW
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        in_w, in_h = self.input_size
        img_resized = cv2.resize(img, (in_w, in_h))
        img_float = img_resized.astype(np.float32) / 255.0
        img_chw = np.transpose(img_float, (2,0,1))[None, :].astype(np.float32)
        return img_chw, (in_w, in_h)

    def postprocess(self, outputs, orig_shape, resized_shape, conf_thres=CONF_THRESH):
        """
        Parse outputs shaped (1, C, N) with C = 4 + num_classes (here 9).
        channels 0..3 = xywh (absolute pixels relative to resized input).
        """
        detections = []
        arr = np.array(outputs[0])
        if arr.ndim == 3 and arr.shape[0] == 1:
            C = arr.shape[1]
            expected_C = 4 + len(CLASS_NAMES)
            if C == expected_C:
                mat = arr[0].T  # (N, C)
                in_w, in_h = resized_shape
                orig_h, orig_w = orig_shape[:2]
                x_scale = orig_w / in_w
                y_scale = orig_h / in_h
                for row in mat:
                    x_c = float(row[0]); y_c = float(row[1]); bw = float(row[2]); bh = float(row[3])
                    class_scores = np.array(row[4:4+len(CLASS_NAMES)], dtype=np.float32)
                    class_id = int(np.argmax(class_scores))
                    conf = float(class_scores[class_id])
                    if conf < conf_thres:
                        continue
                    x1,y1,x2,y2 = xywh_to_xyxy(x_c, y_c, bw, bh)
                    # scale to original image size
                    x1 *= x_scale; x2 *= x_scale; y1 *= y_scale; y2 *= y_scale
                    # clip
                    x1 = max(0.0, x1); y1 = max(0.0, y1)
                    x2 = min(orig_w - 1.0, x2); y2 = min(orig_h - 1.0, y2)
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    detections.append({
                        'box':[float(x1), float(y1), float(x2), float(y2)],
                        'score': conf,
                        'class_id': class_id,
                        'centroid': (cx, cy)
                    })
                # apply NMS
                if not detections:
                    return []
                boxes = [d['box'] for d in detections]
                scores = [d['score'] for d in detections]
                keep = nms_numpy(boxes, scores, NMS_IOU_THRESH)
                return [detections[i] for i in keep]
        return []

    def detect(self, frame_bgr):
        orig_shape = frame_bgr.shape
        inp, resized_shape = self.preprocess(frame_bgr)
        outputs = self.session.run(self.output_names, {self.input_name: inp})
        dets = self.postprocess(outputs, orig_shape, resized_shape)
        return dets

class VideoWorker(QtCore.QThread):
    new_frame = QtCore.pyqtSignal(np.ndarray)
    violation_saved = QtCore.pyqtSignal(int, str)  # lane_idx, filepath

    def __init__(self, video_path, detector):
        super().__init__()
        self.video_path = video_path
        self.detector = detector
        self._running = True
        self.tracker = SimpleTracker()
        self.frame_id = 0

    def stop(self):
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Cannot open video:", self.video_path)
            return
        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            self.frame_id += 1

            raw_dets = self.detector.detect(frame)

            # Build candidate list:
            candidates = []
            existing_tracks = list(self.tracker.tracks.values())
            for d in raw_dets:
                cx, cy = d.get('centroid', (None, None))
                in_roi = point_in_poly((cx, cy), ROI_MOTOR) or point_in_poly((cx, cy), ROI_CAR)
                if in_roi:
                    dd = d.copy()
                    dd['in_roi'] = True
                    candidates.append(dd)
                    continue
                overlapped = False
                for t in existing_tracks:
                    # allow matching to existing tracks even if detection is outside ROI
                    if compute_iou(t['box'], d['box']) >= 0.2:
                        overlapped = True
                        break
                if overlapped:
                    dd = d.copy()
                    dd['in_roi'] = False
                    candidates.append(dd)

            # update tracker with candidates
            tracks = self.tracker.update(candidates, self.frame_id)

            # collect ids to remove after processing (for immediate deletion)
            remove_track_ids = []
            # prepare visual overlays for removed tracks (draw one frame)
            removed_visuals = []

            # For each track, detect leave-ROI event and immediate ROI-violation coloring
            for track in tracks:
                prev_box = track.get('prev_box')
                cur_box = track.get('box')
                prev_centroid = None
                if prev_box is not None:
                    prev_centroid = ((prev_box[0] + prev_box[2]) / 2.0, (prev_box[1] + prev_box[3]) / 2.0)
                cur_centroid = ((cur_box[0] + cur_box[2]) / 2.0, (cur_box[1] + cur_box[3]) / 2.0)

                class_id = track['class_id']
                cls_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)

                # immediate violation state when currently inside wrong ROI
                cur_in_car = point_in_poly(cur_centroid, ROI_CAR)
                cur_in_motor = point_in_poly(cur_centroid, ROI_MOTOR)
                immediate_violation = (cur_in_car and cls_name in MOTOR_CLASSES) or (cur_in_motor and cls_name in CAR_CLASSES)

                # Determine if track left ROI this frame (it had prev_in and now cur_out)
                prev_in_car = point_in_poly(prev_centroid, ROI_CAR)
                prev_in_motor = point_in_poly(prev_centroid, ROI_MOTOR)
                cur_out_all = (not cur_in_car) and (not cur_in_motor)
                ever_in = bool(track.get('ever_in_roi', False))

                left_roi_now = ever_in and ((prev_in_car and cur_out_all) or (prev_in_motor and cur_out_all))

                # If left ROI now:
                if left_roi_now:
                    # if violation on leave (motor left car ROI or car left motor ROI): capture then remove
                    is_violation_on_leave = False
                    lane_idx = None
                    if prev_in_car and (not cur_in_car) and (cls_name in MOTOR_CLASSES):
                        is_violation_on_leave = True
                        lane_idx = 0
                    if prev_in_motor and (not cur_in_motor) and (cls_name in CAR_CLASSES):
                        is_violation_on_leave = True
                        lane_idx = 1

                    if is_violation_on_leave and (not track.get('captured', False)):
                        # capture
                        if track.get('age', 1) >= 1:
                            h,w = frame.shape[:2]
                            x1,y1,x2,y2 = map(int, cur_box)
                            pad = 5
                            x1c = max(0, x1-pad); y1c = max(0, y1-pad)
                            x2c = min(w-1, x2+pad); y2c = min(h-1, y2+pad)
                            crop = frame[y1c:y2c, x1c:x2c]
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            filename = os.path.join(VIOLATIONS_DIR, f"violation_lane{lane_idx}_{ts}.jpg")
                            cv2.imwrite(filename, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                            track['captured'] = True
                            self.violation_saved.emit(lane_idx, filename)
                            # schedule removal
                            remove_track_ids.append(track['id'])
                            # add removed_visuals to draw one frame (red)
                            removed_visuals.append((cur_box, (0,0,255), f"VIOLATION {cls_name}"))
                    else:
                        # not a violation, but left ROI -> remove track (no capture)
                        remove_track_ids.append(track['id'])
                        # draw one-frame overlay in neutral color (gray)
                        removed_visuals.append((cur_box, (200,200,200), f"LEFT ROI {cls_name}"))

            # remove captured/left tracks immediately to free tracker resources
            for rid in remove_track_ids:
                if rid in self.tracker.tracks:
                    del self.tracker.tracks[rid]

            # Visualization: ROI polygons and tracked boxes
            frame_vis = frame.copy()
            cv2.polylines(frame_vis, [np.array(ROI_MOTOR, np.int32).reshape((-1,1,2))], True, (255,0,0), 2)
            cv2.polylines(frame_vis, [np.array(ROI_CAR, np.int32).reshape((-1,1,2))], True, (0,255,0), 2)

            # draw remaining tracks
            for tid, track in list(self.tracker.tracks.items()):
                x1,y1,x2,y2 = map(int, track['box'])
                class_id = track['class_id']
                cls_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)
                centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                cur_in_car = point_in_poly(centroid, ROI_CAR)
                cur_in_motor = point_in_poly(centroid, ROI_MOTOR)
                immediate_violation = (cur_in_car and cls_name in MOTOR_CLASSES) or (cur_in_motor and cls_name in CAR_CLASSES)
                if immediate_violation or track.get('captured', False):
                    color = (0,0,255)  # red
                    label = f"VIOLATION {cls_name}"
                else:
                    color = (0,255,0)  # green
                    label = f"ID{tid}:{cls_name}"
                cv2.rectangle(frame_vis, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame_vis, label, (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # draw one-frame overlays for removed tracks (so user sees the box before it disappears)
            for box, color, label in removed_visuals:
                x1,y1,x2,y2 = map(int, box)
                cv2.rectangle(frame_vis, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame_vis, label, (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            self.new_frame.emit(frame_vis)
            time.sleep(0.02)
        cap.release()

class MainWindow(QtWidgets.QWidget):
    def __init__(self, model_path, video_path):
        super().__init__()
        self.setWindowTitle("Lane Violation Detector")
        self.detector = ONNXDetector(model_path)
        # Left: video display
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(960,540)
        self.video_label.setStyleSheet("background-color: black;")
        # Right: two panels each with a title label and image label
        self.top_title = QtWidgets.QLabel("Làn ô tô")
        self.top_title.setAlignment(QtCore.Qt.AlignCenter)
        self.top_title.setStyleSheet("font-weight:bold; color: black;")
        self.lane_top_label = QtWidgets.QLabel()
        self.lane_top_label.setFixedSize(320,240)
        self.lane_top_label.setStyleSheet("background-color: #222; color: white;")
        self.bottom_title = QtWidgets.QLabel("Làn xe máy")
        self.bottom_title.setAlignment(QtCore.Qt.AlignCenter)
        self.bottom_title.setStyleSheet("font-weight:bold; color: black;")
        self.lane_bottom_label = QtWidgets.QLabel()
        self.lane_bottom_label.setFixedSize(320,240)
        self.lane_bottom_label.setStyleSheet("background-color: #222; color: white;")
        # history (keeps filenames) but UI shows only newest
        self.history = {0: deque(maxlen=HISTORY_CAP), 1: deque(maxlen=HISTORY_CAP)}

        # layout right side
        right_layout = QtWidgets.QVBoxLayout()
        # top
        top_box = QtWidgets.QVBoxLayout()
        top_box.addWidget(self.top_title)
        top_box.addWidget(self.lane_top_label)
        # bottom
        bottom_box = QtWidgets.QVBoxLayout()
        bottom_box.addWidget(self.bottom_title)
        bottom_box.addWidget(self.lane_bottom_label)
        right_layout.addLayout(top_box)
        right_layout.addLayout(bottom_box)
        right_layout.addStretch()

        main_layout = QtWidgets.QHBoxLayout()
        main_layout.addWidget(self.video_label)
        main_layout.addLayout(right_layout)
        self.setLayout(main_layout)

        # Worker
        self.worker = VideoWorker(video_path, self.detector)
        self.worker.new_frame.connect(self.update_frame)
        self.worker.violation_saved.connect(self.on_violation_saved)
        self.worker.start()

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait(2000)
        super().closeEvent(event)

    @QtCore.pyqtSlot(np.ndarray)
    def update_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(), QtCore.Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    @QtCore.pyqtSlot(int, str)
    def on_violation_saved(self, lane_idx, filepath):
        # add to history and update UI to show newest
        self.history[lane_idx].appendleft(filepath)
        pix = QtGui.QPixmap(filepath)
        if pix.isNull():
            return
        lbl = self.lane_top_label if lane_idx == 0 else self.lane_bottom_label
        scaled = pix.scaled(lbl.width(), lbl.height(), QtCore.Qt.KeepAspectRatio)
        lbl.setPixmap(scaled)

def parse_args():
    """
    Accepts optional CLI args --model and --video.
    If not provided, falls back to hardcoded paths (convenient for IDE runs).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", help="Path to ONNX model", default=None)
    parser.add_argument("--video", "-v", help="Path to input video (.mp4)", default=None)
    args = parser.parse_args()
    if not args.model or not args.video:
        # fallback hardcoded paths (edit these if your files are elsewhere)
        args.model = r"D:\Jetbrain Projects\laneDetection\modelV.onnx"
        args.video = r"D:\Jetbrain Projects\laneDetection\sample.mp4"
    # validate
    if not os.path.isfile(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        sys.exit(1)
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video file not found: {args.video}")
        sys.exit(1)
    return args

def main():
    args = parse_args()
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(args.model, args.video)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()