import numpy as np
import onnxruntime as ort
import cv2
import sys

MODEL = "modelV.onnx"  # sửa nếu cần
IMG = "sample.jpg"    # ảnh mẫu (bất kỳ ảnh có phương tiện)

def preprocess(img_path, input_shape):
    img = cv2.imread(img_path)
    if img is None:
        raise RuntimeError("Không thể đọc ảnh: " + img_path)
    orig_h, orig_w = img.shape[:2]
    _, c, h, w = input_shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (w, h))
    img_norm = img_resized.astype(np.float32) / 255.0
    inp = np.transpose(img_norm, (2,0,1))[None, :].astype(np.float32)
    return inp, (orig_h, orig_w), (h, w)

def main():
    sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
    print("Inputs:")
    for i in sess.get_inputs():
        print(" ", i.name, "shape:", i.shape, "type:", i.type)
    print("\nOutputs:")
    for o in sess.get_outputs():
        print(" ", o.name, "shape:", o.shape, "type:", o.type)

    inp_meta = sess.get_inputs()[0]
    inp_shape = inp_meta.shape  # e.g. [1,3,416,736]
    try:
        inp, orig_shape, resized_shape = preprocess(IMG, inp_shape)
    except Exception as e:
        print("Lỗi preprocess:", e)
        print("Bạn cần đặt 1 file sample.jpg cùng thư mục hoặc sửa biến IMG trong file.")
        sys.exit(1)

    outputs = sess.run(None, {inp_meta.name: inp})
    out = outputs[0]
    print("\nRaw output shape:", np.array(out).shape)
    arr = np.array(out)
    print("dtype:", arr.dtype)
    # nếu shape (1, C, N) -> transpose -> (N, C)
    if arr.ndim == 3 and arr.shape[0] == 1:
        C = arr.shape[1]
        N = arr.shape[2]
        print("Interpreting as (1, C, N). C=", C, "N=", N)
        arr2 = arr[0].T  # (N, C)
        print("Transposed shape (N, C):", arr2.shape)
        # stats for channels 0..min(7,C-1)
        for ch in range(min(C, 9)):
            col = arr2[:, ch]
            print(f" channel {ch}: min={col.min():.6f}, max={col.max():.6f}, mean={col.mean():.6f}")
        print("\nExample first 5 rows (first 5 predictions):")
        np.set_printoptions(precision=6, suppress=True)
        print(arr2[:5])
        # check whether channels 0..3 are in [0,1]
        ch0_3 = arr2[:, :4]
        frac_in_0_1 = ((ch0_3 >= 0) & (ch0_3 <= 1)).all(axis=1).mean()
        print(f"\nFraction of predictions with channels 0..3 in [0,1]: {frac_in_0_1:.3f}")
        # check class-scores range
        if C >= 5:
            class_scores = arr2[:, 4:4+5]
            print("class scores stats (first class): min/max/mean:", class_scores[:,0].min(), class_scores[:,0].max(), class_scores[:,0].mean())
    else:
        print("Output has unexpected ndim. Dumping head:")
        print(arr.flatten()[:100])

if __name__ == "__main__":
    main()