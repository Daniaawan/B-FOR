"""COCO-format data loading with FPN-level assignment and level-stratified batches."""
import json
import math
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import tensorflow as tf

from .config import IMG_SIZE, MAX_BOXES

img_size = IMG_SIZE
m_boxes = MAX_BOXES


def coco_data_generator_stratified(
    image_folder,
    coco_json_path,
    batch_size,
    image_size=(448,448),
    max_bboxes=10,
    shuffle=True,
    include_crowd=False,
    categories_to_keep=None,
    preprocess_fn=None,

    require_levels=("P3","P4","P5"),
    min_images_per_level=1,
    allow_repeat_within_batch=False,
):
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}

    if categories_to_keep is not None:
        name_by_id = {c["id"]: c["name"] for c in coco["categories"]}
        keep_ids = {cid for cid, name in name_by_id.items()
                    if name in set(categories_to_keep)}
    else:
        keep_ids = None

    boxes_by_file = defaultdict(list)
    for ann in coco["annotations"]:
        if not include_crowd and ann.get("iscrowd", 0) == 1:
            continue
        if keep_ids is not None and ann["category_id"] not in keep_ids:
            continue
        fn = id_to_file.get(ann["image_id"])
        if fn is not None:
            boxes_by_file[fn].append(ann["bbox"])  # [x,y,w,h]

    image_names_all = [
        fn for fn in id_to_file.values()
        if os.path.exists(os.path.join(image_folder, fn))
    ]
    if not image_names_all:
        raise RuntimeError("No valid images found.")

    target_w, target_h = image_size
    assert target_w == target_h, "Assuming square images."

    def assign_fpn_level(x1, y1, x2, y2):
        box_size = math.sqrt(max((x2 - x1), 0.0) * max((y2 - y1), 0.0))
        if box_size < 64:
            return "P3"
        elif box_size < 96:
            return "P4"
        else:
            return "P5"

    has_level = {fn: set() for fn in image_names_all}

    for fn in image_names_all:

        img_path = os.path.join(image_folder, fn)
        img = cv2.imread(img_path)
        if img is None:
            continue
        orig_h, orig_w = img.shape[:2]
        square_size = max(orig_w, orig_h)

        if orig_w > orig_h:
            pad_top = (square_size - orig_h) // 2
            pad_left = 0
        else:
            pad_left = (square_size - orig_w) // 2
            pad_top = 0

        scale = target_w / float(square_size)

        for (x, y, w, h) in boxes_by_file.get(fn, []):
            x1 = (x + pad_left) * scale
            y1 = (y + pad_top) * scale
            x2 = (x + w + pad_left) * scale
            y2 = (y + h + pad_top) * scale

            x1 = np.clip(x1, 0, target_w)
            y1 = np.clip(y1, 0, target_h)
            x2 = np.clip(x2, 0, target_w)
            y2 = np.clip(y2, 0, target_h)

            if x2 <= x1 or y2 <= y1:
                continue

            lvl = assign_fpn_level(x1, y1, x2, y2)
            has_level[fn].add(lvl)

    pools = {lvl: [] for lvl in require_levels}
    rest_pool = []

    for fn in image_names_all:
        any_req = False
        for lvl in require_levels:
            if lvl in has_level[fn]:
                pools[lvl].append(fn)
                any_req = True
        if not any_req:
            rest_pool.append(fn)

    for lvl in require_levels:
        if len(pools[lvl]) == 0:
            raise RuntimeError(f"No images found containing level {lvl}. Cannot stratify.")

    all_pool = list(image_names_all)

    while True:
        if shuffle:
            for lvl in require_levels:
                random.shuffle(pools[lvl])
            random.shuffle(all_pool)

        while True:
            chosen = []

            for lvl in require_levels:
                for _ in range(min_images_per_level):
                    fn = random.choice(pools[lvl])
                    if (not allow_repeat_within_batch) and (fn in chosen):
                        tries = 0
                        while fn in chosen and tries < 20:
                            fn = random.choice(pools[lvl])
                            tries += 1
                    chosen.append(fn)

            if len(chosen) > batch_size:
                chosen = chosen[:batch_size]

            while len(chosen) < batch_size:
                fn = random.choice(all_pool)
                if (not allow_repeat_within_batch) and (fn in chosen):
                    continue
                chosen.append(fn)

            B = len(chosen)
            X = np.zeros((B, target_h, target_w, 3), dtype=np.float32)
            y_P3 = np.zeros((B, max_bboxes, 4), dtype=np.float32)
            y_P4 = np.zeros((B, max_bboxes, 4), dtype=np.float32)
            y_P5 = np.zeros((B, max_bboxes, 4), dtype=np.float32)

            for bi, img_name in enumerate(chosen):
                img_path = os.path.join(image_folder, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    raise ValueError(f"Failed to load image: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                orig_h, orig_w = img.shape[:2]
                square_size = max(orig_w, orig_h)
                square_img = np.zeros((square_size, square_size, 3), dtype=img.dtype)

                if orig_w > orig_h:
                    pad_top = (square_size - orig_h) // 2
                    pad_left = 0
                else:
                    pad_left = (square_size - orig_w) // 2
                    pad_top = 0

                square_img[pad_top:pad_top + orig_h, pad_left:pad_left + orig_w] = img

                scale = target_w / float(square_size)
                resized = cv2.resize(square_img, (target_w, target_h)).astype(np.float32) / 255.0
                if preprocess_fn is not None:
                    resized = preprocess_fn(resized)
                X[bi] = resized

                boxes_by_level = {"P3": [], "P4": [], "P5": []}

                for (x, y, w, h) in boxes_by_file.get(img_name, []):
                    x1 = (x + pad_left) * scale
                    y1 = (y + pad_top) * scale
                    x2 = (x + w + pad_left) * scale
                    y2 = (y + h + pad_top) * scale

                    x1 = np.clip(x1, 0, target_w)
                    y1 = np.clip(y1, 0, target_h)
                    x2 = np.clip(x2, 0, target_w)
                    y2 = np.clip(y2, 0, target_h)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    lvl = assign_fpn_level(x1, y1, x2, y2)
                    boxes_by_level[lvl].append([x1, y1, x2, y2])

                for lvl, target in zip(["P3", "P4", "P5"], [y_P3, y_P4, y_P5]):
                    boxes = boxes_by_level[lvl]
                    if len(boxes) > max_bboxes:
                        boxes = random.sample(boxes, max_bboxes)
                    if len(boxes) > 0:
                        target[bi, :len(boxes)] = np.asarray(boxes, dtype=np.float32)

            yield X, {"P3": y_P3, "P4": y_P4, "P5": y_P5}


def make_dataset_from_coco_generator(
    image_folder,
    coco_json_path,
    batch_size,
    shuffle,
    image_size=img_size,
    max_bboxes=m_boxes,
    include_crowd=False,
    categories_to_keep=None,
    preprocess_fn=None,
):

    output_signature = (
    tf.TensorSpec(shape=(None, image_size[0], image_size[1], 3), dtype=tf.float32),
    {
        "P3": tf.TensorSpec(shape=(None, max_bboxes, 4), dtype=tf.float32),
        "P4": tf.TensorSpec(shape=(None, max_bboxes, 4), dtype=tf.float32),
        "P5": tf.TensorSpec(shape=(None, max_bboxes, 4), dtype=tf.float32),
    }
)

    def _gen():

        yield from coco_data_generator_stratified(
            image_folder=image_folder,
            coco_json_path=coco_json_path,
            batch_size=batch_size,
            image_size=image_size,
            max_bboxes=max_bboxes,
            require_levels=("P3","P4","P5"),
            min_images_per_level=1,
            allow_repeat_within_batch=False)
    ds = tf.data.Dataset.from_generator(_gen, output_signature=output_signature)
    ds = ds.repeat()
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


def count_coco_images(coco_json_path, image_folder, require_boxes=False):
    with open(coco_json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    id_to_file = {img["id"]: img["file_name"] for img in d["images"]}
    if require_boxes:
        img_ids_with_anns = {ann["image_id"] for ann in d["annotations"]}
        names = [id_to_file[i] for i in img_ids_with_anns if i in id_to_file]
    else:
        names = list(id_to_file.values())
    names = [n for n in names if os.path.exists(os.path.join(image_folder, n))]
    return len(names)
