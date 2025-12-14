#!/usr/bin/env python3
""" 
Lane violation detector GUI (PyQt5) using an ONNX model.
Optimized version to hit higher FPS on GPU (CUDA) + faster postprocess/UI.

Key changes vs main_cpu.py:
- Use onnxruntime CUDAExecutionProvider (GPU) with CPU fallback.
- Vectorized decode + cv2.dnn.NMSBoxes (fast C++ NMS) instead of Python-loop + nms_numpy.
- Precompute ROI contours to avoid np.array allocations in point_in_poly.
- Optional UI stride so you can process at high FPS but refresh GUI at e.g. 30 FPS.
- Remove fixed time.sleep(0.02) FPS cap.

NOTE:
- This keeps your original logic: track vehicles, mark immediate violation when in wrong ROI,
  capture once when leaving ROI as violation, then remove tracks.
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
ROI_CAR   = [(480, 300), (785, 300), (850, 355), (390, 355)]
ROI_MOTOR = [(787, 300), (1340, 300), (1650, 355), (852, 355)]

# Precompute contours once (big micro-optimization)
ROI_CAR_CNT = np.asarray(ROI_CAR, dtype=np.int32)
ROI_MOTOR_CNT = np.asarray(ROI_MOTOR, dtype=np.int32)
ROI_CAR_POLYLINE = ROI_CAR_CNT.reshape((-1, 1, 2))
ROI_MOTOR_POLYLINE = ROI_MOTOR_CNT.reshape((-1, 1, 2))

# Model input size (from inspect): width=736, height=416
MODEL_INPUT_W = 736
MODEL_INPUT_H = 416

CONF_THRESH = 0.30
NMS_IOU_THRESH = 0.45

# Keep only top-K predictions before NMS (after conf filter) to reduce NMS load.
TOPK_BEFORE_NMS = 300

HISTORY_CAP = 10

# Tracker params
IOU_MATCH_THRESH = 0.3
MAX_MISSED_FRAMES = 30

# UI tuning
UI_EMIT_EVERY = 1  # 1 = emit every frame; 2 = emit 1/2 frames; 3 = emit 1/3 frames...

# Output folder
VIOLATIONS_DIR = "violations"
os.makedirs(VIOLATIONS_DIR, exist_ok=True)
# ----------------


def point_in_contour(point, contour: np.ndarray) -> bool:
    if point is None:
        return False
    p = (int(point[0]), int(point[1]))
    return cv2.pointPolygonTest(contour, p, measureDist=False) >= 0


def compute_iou(boxA, boxB):
    # boxes are [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0.0, xB - xA + 1.0)
    interH = max(0.0, yB - yA + 1.0)
    interArea = interW * interH
    boxAArea = max(0.0, (boxA[2] - boxA[0] + 1.0)) * max(0.0, (boxA[3] - boxA[1] + 1.0))
    boxBArea = max(0.0, (boxB[2] - boxB[0] + 1.0)) * max(0.0, (boxB[3] - boxB[1] + 1.0))
    denom = float(boxAArea + boxBArea - interArea)
    if denom <= 0.0:
        return 0.0
    return interArea / denom


class SimpleTracker:
    """IoU-based tracker (keeps your original logic)."""

    def __init__(self, iou_thresh=IOU_MATCH_THRESH, max_missed=MAX_MISSED_FRAMES):
        self.next_id = 1
        self.tracks = {}  # id -> track dict
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed

    def update(self, detections, frame_id):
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
                if det.get('in_roi', False):
                    track['ever_in_roi'] = True
            else:
                track['missed'] = frame_id - track['last_seen']

        # create new tracks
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
                'ever_in_roi': bool(det.get('in_roi', False)),
            }

        # remove stale
        to_del = []
        for tid, track in list(self.tracks.items()):
            if frame_id - track['last_seen'] > self.max_missed:
                to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        return list(self.tracks.values())


class ONNXDetector:
    def __init__(self, model_path, input_size=(MODEL_INPUT_W, MODEL_INPUT_H), prefer_trt=False):
        self.input_size = input_size  # (w,h)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Providers: CUDA first, CPU fallback.
        # If your ORT build exposes TensorRT EP, you can try prefer_trt=True.
        providers = []
        if prefer_trt and 'TensorrtExecutionProvider' in ort.get_available_providers():
            providers.append('TensorrtExecutionProvider')
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.append('CUDAExecutionProvider')
        providers.append('CPUExecutionProvider')

        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        print('[ORT] Available providers :', ort.get_available_providers())
        print('[ORT] Session providers   :', self.session.get_providers())

        # Warm-up (allocations)
        dummy = np.zeros((1, 3, input_size[1], input_size[0]), dtype=np.float32)
        try:
            self.session.run(self.output_names, {self.input_name: dummy})
        except Exception as e:
            print('[ORT] Warm-up failed:', e)

    def preprocess(self, frame_bgr):
        # BGR->RGB, resize to model input (w,h), normalize [0,1], NCHW
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        in_w, in_h = self.input_size
        img_resized = cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        img_float = img_resized.astype(np.float32) / 255.0
        # HWC -> CHW
        img_chw = np.transpose(img_float, (2, 0, 1))
        # add batch dim + ensure contiguous
        inp = np.ascontiguousarray(img_chw[None, :, :, :], dtype=np.float32)
        return inp, (in_w, in_h)

    def postprocess(self, outputs, orig_shape, resized_shape, conf_thres=CONF_THRESH):
        """Vectorized decode for outputs shaped (1, C, N) with C=4+num_classes."""
        ncls = len(CLASS_NAMES)
        arr = outputs[0]
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr)

        if arr.ndim != 3 or arr.shape[0] != 1:
            return []

        arr = arr[0]  # (C, N)
        C, N = arr.shape
        expected_C = 4 + ncls
        if C != expected_C:
            return []

        mat = arr.T  # (N, C)
        xywh = mat[:, :4]
        cls_scores = mat[:, 4:4 + ncls]

        class_id = cls_scores.argmax(axis=1)
        conf = cls_scores[np.arange(N), class_id]

        keep = conf >= conf_thres
        if not np.any(keep):
            return []

        xywh = xywh[keep]
        conf = conf[keep]
        class_id = class_id[keep]

        # Optional top-k
        if TOPK_BEFORE_NMS and conf.shape[0] > TOPK_BEFORE_NMS:
            order = np.argsort(conf)[::-1][:TOPK_BEFORE_NMS]
            xywh = xywh[order]
            conf = conf[order]
            class_id = class_id[order]

        in_w, in_h = resized_shape
        orig_h, orig_w = orig_shape[:2]
        x_scale = orig_w / in_w
        y_scale = orig_h / in_h

        x_c = xywh[:, 0]
        y_c = xywh[:, 1]
        bw = xywh[:, 2]
        bh = xywh[:, 3]

        x1 = (x_c - bw / 2.0) * x_scale
        y1 = (y_c - bh / 2.0) * y_scale
        x2 = (x_c + bw / 2.0) * x_scale
        y2 = (y_c + bh / 2.0) * y_scale

        x1 = np.clip(x1, 0.0, orig_w - 1.0)
        y1 = np.clip(y1, 0.0, orig_h - 1.0)
        x2 = np.clip(x2, 0.0, orig_w - 1.0)
        y2 = np.clip(y2, 0.0, orig_h - 1.0)

        # cv2.dnn.NMSBoxes wants [x,y,w,h]
        w = (x2 - x1).astype(np.float32)
        h = (y2 - y1).astype(np.float32)
        boxes_xywh = np.stack([x1, y1, w, h], axis=1).astype(np.float32)

        idxs = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh.tolist(),
            scores=conf.astype(float).tolist(),
            score_threshold=float(conf_thres),
            nms_threshold=float(NMS_IOU_THRESH),
        )
        if idxs is None or len(idxs) == 0:
            return []

        idxs = np.array(idxs).reshape(-1)

        detections = []
        for i in idxs:
            x1i = float(x1[i]); y1i = float(y1[i]); x2i = float(x2[i]); y2i = float(y2[i])
            cx = (x1i + x2i) / 2.0
            cy = (y1i + y2i) / 2.0
            detections.append({
                'box': [x1i, y1i, x2i, y2i],
                'score': float(conf[i]),
                'class_id': int(class_id[i]),
                'centroid': (cx, cy),
            })
        return detections

    def detect(self, frame_bgr):
        orig_shape = frame_bgr.shape
        inp, resized_shape = self.preprocess(frame_bgr)
        outputs = self.session.run(self.output_names, {self.input_name: inp})
        return self.postprocess(outputs, orig_shape, resized_shape)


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

        # FPS monitor
        self._t0 = time.perf_counter()
        self._n = 0

    def stop(self):
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print('Cannot open video:', self.video_path)
            return

        # reduce latency for some backends (may be ignored for file playback)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            self.frame_id += 1

            t_start = time.perf_counter()
            raw_dets = self.detector.detect(frame)

            # Build candidate list (keeps your original logic)
            candidates = []
            existing_tracks = list(self.tracker.tracks.values())
            for d in raw_dets:
                cx, cy = d.get('centroid', (None, None))
                in_roi = point_in_contour((cx, cy), ROI_MOTOR_CNT) or point_in_contour((cx, cy), ROI_CAR_CNT)
                if in_roi:
                    dd = d.copy()
                    dd['in_roi'] = True
                    candidates.append(dd)
                    continue

                overlapped = False
                for t in existing_tracks:
                    if compute_iou(t['box'], d['box']) >= 0.2:
                        overlapped = True
                        break
                if overlapped:
                    dd = d.copy()
                    dd['in_roi'] = False
                    candidates.append(dd)

            tracks = self.tracker.update(candidates, self.frame_id)

            remove_track_ids = []
            removed_visuals = []

            for track in tracks:
                prev_box = track.get('prev_box')
                cur_box = track.get('box')

                prev_centroid = None
                if prev_box is not None:
                    prev_centroid = ((prev_box[0] + prev_box[2]) / 2.0, (prev_box[1] + prev_box[3]) / 2.0)
                cur_centroid = ((cur_box[0] + cur_box[2]) / 2.0, (cur_box[1] + cur_box[3]) / 2.0)

                class_id = track['class_id']
                cls_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)

                cur_in_car = point_in_contour(cur_centroid, ROI_CAR_CNT)
                cur_in_motor = point_in_contour(cur_centroid, ROI_MOTOR_CNT)

                prev_in_car = point_in_contour(prev_centroid, ROI_CAR_CNT)
                prev_in_motor = point_in_contour(prev_centroid, ROI_MOTOR_CNT)

                cur_out_all = (not cur_in_car) and (not cur_in_motor)
                ever_in = bool(track.get('ever_in_roi', False))

                left_roi_now = ever_in and ((prev_in_car and cur_out_all) or (prev_in_motor and cur_out_all))

                if left_roi_now:
                    is_violation_on_leave = False
                    lane_idx = None

                    if prev_in_car and (not cur_in_car) and (cls_name in MOTOR_CLASSES):
                        is_violation_on_leave = True
                        lane_idx = 0
                    if prev_in_motor and (not cur_in_motor) and (cls_name in CAR_CLASSES):
                        is_violation_on_leave = True
                        lane_idx = 1

                    if is_violation_on_leave and (not track.get('captured', False)):
                        h_img, w_img = frame.shape[:2]
                        x1, y1, x2, y2 = map(int, cur_box)
                        pad = 5
                        x1c = max(0, x1 - pad)
                        y1c = max(0, y1 - pad)
                        x2c = min(w_img - 1, x2 + pad)
                        y2c = min(h_img - 1, y2 + pad)
                        crop = frame[y1c:y2c, x1c:x2c]
                        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                        filename = os.path.join(VIOLATIONS_DIR, f'violation_lane{lane_idx}_{ts}.jpg')
                        cv2.imwrite(filename, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        track['captured'] = True
                        self.violation_saved.emit(lane_idx, filename)

                        remove_track_ids.append(track['id'])
                        removed_visuals.append((cur_box, (0, 0, 255), f'VIOLATION {cls_name}'))
                    else:
                        remove_track_ids.append(track['id'])
                        removed_visuals.append((cur_box, (200, 200, 200), f'LEFT ROI {cls_name}'))

            # remove tracks immediately
            for rid in remove_track_ids:
                self.tracker.tracks.pop(rid, None)

            # Visualization
            frame_vis = frame  # draw in-place (no frame.copy())
            cv2.polylines(frame_vis, [ROI_MOTOR_POLYLINE], True, (255, 0, 0), 2)
            cv2.polylines(frame_vis, [ROI_CAR_POLYLINE], True, (0, 255, 0), 2)

            for tid, track in list(self.tracker.tracks.items()):
                x1, y1, x2, y2 = map(int, track['box'])
                class_id = track['class_id']
                cls_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)

                centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                cur_in_car = point_in_contour(centroid, ROI_CAR_CNT)
                cur_in_motor = point_in_contour(centroid, ROI_MOTOR_CNT)
                immediate_violation = (cur_in_car and cls_name in MOTOR_CLASSES) or (cur_in_motor and cls_name in CAR_CLASSES)

                if immediate_violation or track.get('captured', False):
                    color = (0, 0, 255)
                    label = f'VIOLATION {cls_name}'
                else:
                    color = (0, 255, 0)
                    label = f'ID{tid}:{cls_name}'

                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame_vis, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            for box, color, label in removed_visuals:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame_vis, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # FPS monitor (includes everything in this thread)
            self._n += 1
            if self._n % 60 == 0:
                dt = time.perf_counter() - self._t0
                fps = 60.0 / max(dt, 1e-9)
                print(f'[FPS] ~{fps:.1f} fps (thread)')
                self._t0 = time.perf_counter()

            # Emit to UI with stride
            if UI_EMIT_EVERY <= 1 or (self.frame_id % UI_EMIT_EVERY == 0):
                self.new_frame.emit(frame_vis)

        cap.release()


class MainWindow(QtWidgets.QWidget):
    def __init__(self, model_path, video_path, prefer_trt=False):
        super().__init__()
        self.setWindowTitle('Lane Violation Detector')
        self.detector = ONNXDetector(model_path, prefer_trt=prefer_trt)

        # Left: video display
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(960, 540)
        self.video_label.setStyleSheet('background-color: black;')

        # Right: two panels each with a title label and image label
        self.top_title = QtWidgets.QLabel('Làn ô tô')
        self.top_title.setAlignment(QtCore.Qt.AlignCenter)
        self.top_title.setStyleSheet('font-weight:bold; color: black;')

        self.lane_top_label = QtWidgets.QLabel()
        self.lane_top_label.setFixedSize(320, 240)
        self.lane_top_label.setStyleSheet('background-color: #222; color: white;')

        self.bottom_title = QtWidgets.QLabel('Làn xe máy')
        self.bottom_title.setAlignment(QtCore.Qt.AlignCenter)
        self.bottom_title.setStyleSheet('font-weight:bold; color: black;')

        self.lane_bottom_label = QtWidgets.QLabel()
        self.lane_bottom_label.setFixedSize(320, 240)
        self.lane_bottom_label.setStyleSheet('background-color: #222; color: white;')

        self.history = {0: deque(maxlen=HISTORY_CAP), 1: deque(maxlen=HISTORY_CAP)}

        right_layout = QtWidgets.QVBoxLayout()
        top_box = QtWidgets.QVBoxLayout()
        top_box.addWidget(self.top_title)
        top_box.addWidget(self.lane_top_label)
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

        self.worker = VideoWorker(video_path, self.detector)
        self.worker.new_frame.connect(self.update_frame)
        self.worker.violation_saved.connect(self.on_violation_saved)
        self.worker.start()

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait(2000)
        super().closeEvent(event)

    @QtCore.pyqtSlot(np.ndarray)
    def update_frame(self, frame_bgr):
        # Avoid cv2.cvtColor (RGB swap) by using QImage.Format_BGR888
        h, w, ch = frame_bgr.shape
        bytes_per_line = ch * w
        fmt = getattr(QtGui.QImage, 'Format_BGR888', QtGui.QImage.Format_RGB888)
        qimg = QtGui.QImage(frame_bgr.data, w, h, bytes_per_line, fmt)
        # Use FastTransformation to reduce scaling cost
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.width(),
            self.video_label.height(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.FastTransformation,
        )
        self.video_label.setPixmap(pix)

    @QtCore.pyqtSlot(int, str)
    def on_violation_saved(self, lane_idx, filepath):
        self.history[lane_idx].appendleft(filepath)
        pix = QtGui.QPixmap(filepath)
        if pix.isNull():
            return
        lbl = self.lane_top_label if lane_idx == 0 else self.lane_bottom_label
        scaled = pix.scaled(lbl.width(), lbl.height(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation)
        lbl.setPixmap(scaled)


def parse_args():
    global UI_EMIT_EVERY
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', help='Path to ONNX model', default=None)
    parser.add_argument('--video', '-v', help='Path to input video (.mp4)', default=None)
    parser.add_argument('--prefer-trt', action='store_true', help='Try TensorRT EP if available in onnxruntime')
    parser.add_argument('--ui-every', type=int, default=UI_EMIT_EVERY, help='Emit UI every N frames (default 1)')
    args = parser.parse_args()
    UI_EMIT_EVERY = max(1, int(args.ui_every))

    if not args.model or not args.video:
        args.model = r'D:\\Jetbrain Projects\\laneDetection\\modelV.onnx'
        args.video = r'D:\\Jetbrain Projects\\laneDetection\\sample.mp4'

    if not os.path.isfile(args.model):
        print(f'[ERROR] Model file not found: {args.model}')
        sys.exit(1)
    if not os.path.isfile(args.video):
        print(f'[ERROR] Video file not found: {args.video}')
        sys.exit(1)

    return args


def main():
    args = parse_args()
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(args.model, args.video, prefer_trt=args.prefer_trt)
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
