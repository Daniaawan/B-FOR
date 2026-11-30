"""Decoding of dense object-center / scale fields into boxes, and COCO-style evaluation."""
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .config import IMG_SIZE, LEVELS
from .losses import CustomLoss1, CustomLoss2, CustomLoss2L1
from .metrics import CustomMAE
from .model import CustomFPNModel, FeatureExtractor, FPN, SimilarityMatrixLayer, SumAndNormalizeLayer

INPUT_SIZE = IMG_SIZE[0]

def load_custom_model(model_path):
    custom_objects = {
        "CustomFPNModel": CustomFPNModel,
        "CustomModel": CustomFPNModel,
        "CustomLoss1": CustomLoss1,
        "CustomLoss2": CustomLoss2,
        "CustomLoss2L1": CustomLoss2L1,
        "CustomMAE": CustomMAE,
        "SumAndNormalizeLayer": SumAndNormalizeLayer,
        "SimilarityMatrixLayer": SimilarityMatrixLayer,
        "FeatureExtractor": FeatureExtractor,
        "FPN": FPN,
    }
    return tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)

def preprocess_image_pad_square(img_path, target=INPUT_SIZE, preprocess_fn=None):
    bgr = cv2.imread(img_path)
    if bgr is None:
        raise ValueError(f"Could not read image: {img_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb.shape[:2]

    S = max(orig_w, orig_h)
    square = np.zeros((S, S, 3), dtype=rgb.dtype)

    if orig_w > orig_h:
        pad_top = (S - orig_h) // 2
        pad_left = 0
    else:
        pad_left = (S - orig_w) // 2
        pad_top = 0

    square[pad_top:pad_top + orig_h, pad_left:pad_left + orig_w] = rgb
    scale = target / float(S)

    resized = cv2.resize(square, (target, target)).astype(np.float32) / 255.0
    if preprocess_fn is not None:
        resized = preprocess_fn(resized)

    x = np.expand_dims(resized, 0)  # [1,448,448,3]

    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "square_size": S,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale": scale,
        "target": target,
    }
    return x, bgr, meta

def boxes_padded_to_orig_xyxy(boxes_xyxy_s, meta):
    scale = float(meta["scale"])
    pad_left = float(meta["pad_left"])
    pad_top  = float(meta["pad_top"])
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])

    out = []
    for x1, y1, x2, y2, s in boxes_xyxy_s:
        x1o = x1 / scale - pad_left
        y1o = y1 / scale - pad_top
        x2o = x2 / scale - pad_left
        y2o = y2 / scale - pad_top

        x1o = float(np.clip(x1o, 0.0, orig_w))
        x2o = float(np.clip(x2o, 0.0, orig_w))
        y1o = float(np.clip(y1o, 0.0, orig_h))
        y2o = float(np.clip(y2o, 0.0, orig_h))

        if x2o > x1o and y2o > y1o:
            out.append([x1o, y1o, x2o, y2o, float(s)])
    return out

def filter_boxes_not_on_padding_448(
    boxes_xyxy_s,
    meta,
    keep_mode="overlap",          # "center" or "overlap"
    min_valid_overlap=0.90       # used only when keep_mode="overlap"
):
    """
    boxes_xyxy_s: boxes in resized padded image coordinates, e.g. 448x448.
                  Format: [x1, y1, x2, y2, score]

    Removes detections whose center is in the padded area.

    keep_mode="center":
        keep box only if its center lies inside the real image area.

    keep_mode="overlap":
        keep box only if at least min_valid_overlap fraction of its area
        overlaps the real image area.
    """

    scale = float(meta["scale"])
    pad_left = float(meta["pad_left"])
    pad_top = float(meta["pad_top"])
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])

    valid_x1 = pad_left * scale
    valid_y1 = pad_top * scale
    valid_x2 = (pad_left + orig_w) * scale
    valid_y2 = (pad_top + orig_h) * scale

    kept = []

    for x1, y1, x2, y2, s in boxes_xyxy_s:
        x1, y1, x2, y2, s = map(float, (x1, y1, x2, y2, s))

        if x2 <= x1 or y2 <= y1:
            continue

        if keep_mode == "center":
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            if valid_x1 <= cx <= valid_x2 and valid_y1 <= cy <= valid_y2:
                kept.append([x1, y1, x2, y2, s])

        elif keep_mode == "overlap":
            ix1 = max(x1, valid_x1)
            iy1 = max(y1, valid_y1)
            ix2 = min(x2, valid_x2)
            iy2 = min(y2, valid_y2)

            inter_w = max(0.0, ix2 - ix1)
            inter_h = max(0.0, iy2 - iy1)
            inter_area = inter_w * inter_h

            box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

            if box_area > 0 and inter_area / box_area >= min_valid_overlap:
                kept.append([x1, y1, x2, y2, s])

        else:
            raise ValueError("keep_mode must be 'center' or 'overlap'")

    return kept

@tf.function
def _topk_peaks_from_heatmap(g_map, k, score_thresh, peak_kernel: int):
    g = tf.squeeze(g_map, axis=0)      # [H,W,1]
    g = tf.squeeze(g, axis=-1)         # [H,W]

    g4 = g[None, :, :, None]           # [1,H,W,1]

    ksize = [1, peak_kernel, peak_kernel, 1]
    pooled = tf.nn.max_pool2d(g4, ksize=ksize, strides=1, padding="SAME")
    pooled = tf.squeeze(pooled, axis=[0, 3])  # [H,W]

    is_peak = tf.equal(g, pooled)
    is_peak = tf.logical_and(is_peak, g >= score_thresh)

    peak_idx = tf.where(is_peak)       # [P,2] (y,x)
    P = tf.shape(peak_idx)[0]

    def no_peaks():
        return (tf.zeros([0], tf.int32),
                tf.zeros([0], tf.int32),
                tf.zeros([0], tf.float32))

    def has_peaks():
        peak_scores = tf.gather_nd(g, peak_idx)  # [P]
        k_eff = tf.minimum(k, P)
        top_scores, top_pos = tf.nn.top_k(peak_scores, k=k_eff, sorted=True)
        top_idx = tf.gather(peak_idx, top_pos)   # [k,2]
        ys = tf.cast(top_idx[:, 0], tf.int32)
        xs = tf.cast(top_idx[:, 1], tf.int32)
        return ys, xs, tf.cast(top_scores, tf.float32)

    return tf.cond(P > 0, has_peaks, no_peaks)

@tf.function
def _boxes_from_peaks(pred_level, ys, xs, scores, min_box_px):
    g  = tf.convert_to_tensor(pred_level["gaussian"], tf.float32)
    ch = tf.convert_to_tensor(pred_level["cov_h"], tf.float32)
    cw = tf.convert_to_tensor(pred_level["cov_w"], tf.float32)

    H = tf.cast(tf.shape(g)[1], tf.float32)
    W = tf.cast(tf.shape(g)[2], tf.float32)

    N = tf.shape(scores)[0]

    b0 = tf.zeros([N], tf.int32)
    c0 = tf.zeros([N], tf.int32)
    idx = tf.stack([b0, ys, xs, c0], axis=1)  # [N,4]

    h_norm = tf.gather_nd(ch, idx)  # [N]
    w_norm = tf.gather_nd(cw, idx)  # [N]

    h_px = tf.maximum(h_norm * H, min_box_px)
    w_px = tf.maximum(w_norm * W, min_box_px)

    y = tf.cast(ys, tf.float32)
    x = tf.cast(xs, tf.float32)

    y1 = tf.clip_by_value(y - 0.5 * h_px, 0.0, H - 1.0)
    x1 = tf.clip_by_value(x - 0.5 * w_px, 0.0, W - 1.0)
    y2 = tf.clip_by_value(y + 0.5 * h_px, 0.0, H - 1.0)
    x2 = tf.clip_by_value(x + 0.5 * w_px, 0.0, W - 1.0)

    boxes_xyxy = tf.stack([x1, y1, x2, y2], axis=1)  # [N,4]
    return boxes_xyxy, scores

@tf.function
def _tf_percentile_flat(x: tf.Tensor, q: float) -> tf.Tensor:
    """q in [0,100]. Returns scalar tensor."""
    x = tf.reshape(tf.cast(x, tf.float32), [-1])
    x = tf.sort(x)  # ascending
    n = tf.size(x)

    idx = tf.cast(tf.round((tf.cast(n, tf.float32) - 1.0) * (q / 100.0)), tf.int32)
    idx = tf.clip_by_value(idx, 0, n - 1)
    return x[idx]

@tf.function
def decode_level(pred_level,
                 per_level_topk,
                 percentile,
                 peak_kernel: int,
                 min_box_px):
    """Decode one pyramid level: adaptive percentile threshold, local maxima, top-K, boxes."""

    gaussian = tf.cast(pred_level["gaussian"], tf.float32)

    score_thresh = _tf_percentile_flat(gaussian, percentile)

    ys, xs, sc = _topk_peaks_from_heatmap(
        gaussian,
        k=tf.cast(per_level_topk, tf.int32),
        score_thresh=score_thresh,
        peak_kernel=peak_kernel,
    )

    N = tf.shape(sc)[0]

    def none():
        return (tf.zeros([0, 4], tf.float32), tf.zeros([0], tf.float32))

    def some():
        return _boxes_from_peaks(pred_level, ys, xs, sc, tf.cast(min_box_px, tf.float32))

    return tf.cond(N > 0, some, none)

def cross_level_decode_and_nms(preds,
                              levels=LEVELS,
                              per_level_topk=400,
                              percentile=60.0,
                              peak_kernel=9,
                              min_box_px=6.0,
                              global_topk=800,
                              iou_thresh=0.50,
                              max_dets=100):
    """Decode all levels, keep the global top-K, and apply NMS. Returns [x1, y1, x2, y2, score] lists."""
    all_boxes = []
    all_scores = []

    for lvl in levels:
        b, s = decode_level(
            preds[lvl],
            per_level_topk=per_level_topk,
            percentile=percentile,
            peak_kernel=peak_kernel,
            min_box_px=min_box_px
        )
        if int(b.shape[0]) > 0:
            all_boxes.append(b)
            all_scores.append(s)

    if not all_boxes:
        return []

    boxes = tf.concat(all_boxes, axis=0)      # [N,4] x1,y1,x2,y2
    scores = tf.concat(all_scores, axis=0)    # [N]

    k_eff = tf.minimum(tf.cast(global_topk, tf.int32), tf.shape(scores)[0])
    top_scores, top_idx = tf.nn.top_k(scores, k=k_eff, sorted=True)
    boxes = tf.gather(boxes, top_idx)
    scores = top_scores

    boxes_yxyx = tf.stack([boxes[:,1], boxes[:,0], boxes[:,3], boxes[:,2]], axis=1)

    keep = tf.image.non_max_suppression(
        boxes=boxes_yxyx,
        scores=scores,
        max_output_size=max_dets,
        iou_threshold=iou_thresh
    )

    boxes_final = tf.gather(boxes, keep)
    scores_final = tf.gather(scores, keep)

    out = tf.concat([boxes_final, scores_final[:, None]], axis=1).numpy().tolist()

    return [[float(a), float(b), float(c), float(d), float(s)] for a,b,c,d,s in out]

def run_inference_one_image(
    model,
    image_path,
    preprocess_fn=None,
    per_level_topk=400,
    percentile=60.0,
    peak_kernel=9,
    min_box_px=6.0,
    global_topk=1200,
    iou_thresh=0.50,
    max_dets=100,
):
    """Run B-FOR on one image. Returns boxes in padded-448 and in original image coordinates."""
    x, img_bgr_orig, meta = preprocess_image_pad_square(image_path, target=INPUT_SIZE, preprocess_fn=preprocess_fn)
    preds = model(x, training=False)

    boxes_448 = cross_level_decode_and_nms(
        preds,
        levels=LEVELS,
        per_level_topk=per_level_topk,
        percentile=percentile,
        peak_kernel=peak_kernel,
        min_box_px=min_box_px,
        global_topk=global_topk,
        iou_thresh=iou_thresh,
        max_dets=max_dets,
    )
    boxes_448 = filter_boxes_not_on_padding_448(boxes_448, meta, keep_mode="overlap")
    boxes_orig = boxes_padded_to_orig_xyxy(boxes_448, meta)
    return {
        "preds_raw": preds,
        "boxes_448": boxes_448,
        "boxes_orig": boxes_orig,
        "image_bgr": img_bgr_orig,
        "meta": meta,
    }

def coco_xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]

def load_gt_boxes_for_image(coco_json_path, image_name):
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    img_entry = None
    for img in coco["images"]:
        if img.get("file_name") == image_name:
            img_entry = img
            break
    if img_entry is None:
        return []

    image_id = img_entry["id"]
    annos = [a for a in coco["annotations"] if a.get("image_id") == image_id]
    return [coco_xywh_to_xyxy(a["bbox"]) for a in annos]

def draw_boxes(img_bgr, boxes_xyxy_s, color=(0,0,255), thickness=2, label_prefix=""):
    out = img_bgr.copy()
    for i, (x1,y1,x2,y2,s) in enumerate(boxes_xyxy_s):
        cv2.rectangle(out, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)
    return out

def draw_gt(img_bgr, gt_xyxy, color=(0,255,0), thickness=2):
    out = img_bgr.copy()
    for (x1,y1,x2,y2) in gt_xyxy:
        cv2.rectangle(out, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)
    return out

def write_coco_results_json_fpn(
    model,
    images_dir,
    coco_json_path,
    out_json,
    category_id=1,
    per_level_topk=400,
    percentile=60.0,
    peak_kernel=9,
    min_box_px=6.0,
    global_topk=800,
    iou_thresh=0.50,
    max_dets=100,
    verbose_every=200,
):
    """Run inference on every image of a COCO json and write class-agnostic detections."""
    coco = COCO(coco_json_path)
    results = []

    img_ids = coco.getImgIds()
    for n, img_id in enumerate(img_ids):
        img = coco.loadImgs([img_id])[0]
        image_name = img["file_name"]
        image_path = os.path.join(images_dir, image_name)

        if not os.path.exists(image_path):
            continue

        out = run_inference_one_image(
            model=model,
            image_path=image_path,
            per_level_topk=per_level_topk,
            percentile=percentile,
            peak_kernel=peak_kernel,
            min_box_px=min_box_px,
            global_topk=global_topk,
            iou_thresh=iou_thresh,
            max_dets=max_dets,
        )

        boxes_orig = out.get("boxes_orig", [])
        if boxes_orig is None:
            boxes_orig = []

        W = float(img["width"])
        H = float(img["height"])

        for (x1, y1, x2, y2, s) in boxes_orig:
            x1, y1, x2, y2, s = map(float, (x1, y1, x2, y2, s))

            x1 = float(np.clip(x1, 0.0, W))
            x2 = float(np.clip(x2, 0.0, W))
            y1 = float(np.clip(y1, 0.0, H))
            y2 = float(np.clip(y2, 0.0, H))

            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue

            results.append({
                "image_id": img_id,  # keep the id type used by the annotation file (int or str)
                "category_id": int(category_id),
                "bbox": [x1, y1, w, h],   # COCO format
                "score": float(s),
            })

        if verbose_every and (n + 1) % verbose_every == 0:
            print(f"[{n+1}/{len(img_ids)}] accumulated detections: {len(results)}")

    with open(out_json, "w") as f:
        json.dump(results, f)

    print(f"Wrote {len(results)} detections to {out_json}")

def run_coco_eval(gt_json, pred_json, useCats=0, maxDets=(1, 10, 1000), iouThrs=(0.5,)):
    gt = COCO(gt_json)
    res = gt.loadRes(pred_json)
    e = COCOeval(gt, res, iouType="bbox")
    e.params.useCats = int(useCats)
    e.params.maxDets = list(maxDets)
    e.params.iouThrs = np.array(list(iouThrs), dtype=np.float32)
    e.evaluate()
    e.accumulate()
    e.summarize()
    return e

def print_ar50_breakdown(e: COCOeval, iou=0.5, maxDet=1000):
    recall = e.eval["recall"]
    iouThrs = e.params.iouThrs
    t = int(np.where(np.isclose(iouThrs, iou))[0][0])
    M = e.params.maxDets.index(maxDet)

    def mean_valid(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    if recall.ndim == 5:  # (T,R,K,A,M)
        ar_all   = mean_valid(recall[t, :, 0, 0, M])
        ar_small = mean_valid(recall[t, :, 0, 1, M])
        ar_med   = mean_valid(recall[t, :, 0, 2, M])
        ar_large = mean_valid(recall[t, :, 0, 3, M])
    elif recall.ndim == 4:  # (T,R,A,M)
        ar_all   = mean_valid(recall[t, :, 0, M])
        ar_small = mean_valid(recall[t, :, 1, M])
        ar_med   = mean_valid(recall[t, :, 2, M])
        ar_large = mean_valid(recall[t, :, 3, M])
    else:
        raise RuntimeError(f"Unexpected recall shape: {recall.shape}")

    print(f"\nAR@{iou}, maxDets={maxDet}")
    print("  all  :", ar_all)
    print("  small:", ar_small)
    print("  med  :", ar_med)
    print("  large:", ar_large)
