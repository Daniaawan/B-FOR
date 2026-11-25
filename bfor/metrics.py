"""Center-localization metric used during training (mean pixel error of soft-argmax centers)."""
import tensorflow as tf
from tensorflow.keras.utils import register_keras_serializable

from .config import IMG_SIZE
from .losses import scale_boxes_to_level

img_size = IMG_SIZE


@register_keras_serializable(package="my_package", name="custom_mae")
class CustomMAE(tf.keras.metrics.Metric):
    def __init__(self, name="custom_mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name="total", initializer="zeros", dtype=tf.float32)
        self.count = self.add_weight(name="count", initializer="zeros", dtype=tf.float32)
        self.eps = tf.constant(1e-8, dtype=tf.float32)

    @staticmethod
    def _valid_mask(boxes):
        nonzero = tf.reduce_sum(tf.abs(boxes), axis=-1) > 0
        proper = tf.logical_and(boxes[:, 2] > boxes[:, 0], boxes[:, 3] > boxes[:, 1])
        return tf.logical_and(nonzero, proper)

    def _softargmax2d(self, heat):  # (h,w,1)
        h = tf.shape(heat)[0]
        w = tf.shape(heat)[1]
        hm = tf.squeeze(heat, axis=-1)  # (h,w)
        hm = tf.math.divide_no_nan(hm, tf.reduce_sum(hm) + self.eps)

        xs = tf.cast(tf.range(w), tf.float32)
        ys = tf.cast(tf.range(h), tf.float32)
        xx, yy = tf.meshgrid(xs, ys)

        cx = tf.reduce_sum(xx * hm)
        cy = tf.reduce_sum(yy * hm)
        return cx, cy

    def _pred_center_in_box(self, pred_map, box):
        H = tf.shape(pred_map)[0]
        W = tf.shape(pred_map)[1]

        x1, y1, x2, y2 = tf.unstack(tf.cast(box, tf.float32))

        xmin = tf.clip_by_value(tf.cast(tf.math.floor(x1), tf.int32), 0, W - 1)
        ymin = tf.clip_by_value(tf.cast(tf.math.floor(y1), tf.int32), 0, H - 1)
        xmax = tf.clip_by_value(tf.cast(tf.math.ceil(x2), tf.int32), xmin + 1, W)
        ymax = tf.clip_by_value(tf.cast(tf.math.ceil(y2), tf.int32), ymin + 1, H)

        crop_h = ymax - ymin
        crop_w = xmax - xmin

        crop = tf.image.crop_to_bounding_box(
            pred_map,
            offset_height=ymin,
            offset_width=xmin,
            target_height=crop_h,
            target_width=crop_w,
        )

        cx_rel, cy_rel = self._softargmax2d(crop)
        pred_cx = tf.cast(xmin, tf.float32) + cx_rel
        pred_cy = tf.cast(ymin, tf.float32) + cy_rel
        return pred_cx, pred_cy

    @staticmethod
    def _gt_center(box):
        x1, y1, x2, y2 = tf.unstack(tf.cast(box, tf.float32))
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    def update_state(self, y_true, y_pred, sample_weight=None):
        levels = ["P3","P4","P5"]
        total_err = tf.constant(0.0, tf.float32)
        total_cnt = tf.constant(0.0, tf.float32)

        for lvl in levels:
            boxes_lvl_224 = tf.cast(y_true[lvl], tf.float32)
            pred_lvl      = tf.cast(y_pred[lvl]["gaussian"], tf.float32)  # (B,H,W,1) native

            H = tf.shape(pred_lvl)[1]
            W = tf.shape(pred_lvl)[2]

            boxes_lvl = scale_boxes_to_level(
    boxes_lvl_224,
    in_hw=tf.constant(img_size, tf.int32),
    lvl_hw=tf.stack([H, W])
)
            B = tf.shape(pred_lvl)[0]

            b = tf.constant(0)
            def cond_b(b, total_err, total_cnt):
                return b < B

            def body_b(b, total_err, total_cnt):
                boxes = boxes_lvl[b]  # (M,4)
                pred  = pred_lvl[b]   # (H,W,1)

                mask = self._valid_mask(boxes)
                vboxes = tf.boolean_mask(boxes, mask)  # (K,4)
                K = tf.shape(vboxes)[0]

                i = tf.constant(0)
                img_sum = tf.constant(0.0, tf.float32)

                def cond_i(i, img_sum):
                    return i < K

                def body_i(i, img_sum):
                    box = vboxes[i]
                    gt_cx, gt_cy = self._gt_center(box)
                    pr_cx, pr_cy = self._pred_center_in_box(pred, box)
                    err = tf.sqrt((gt_cx - pr_cx) ** 2 + (gt_cy - pr_cy) ** 2)
                    return i + 1, img_sum + err

                _, img_sum = tf.while_loop(cond_i, body_i, [i, img_sum])

                total_err = total_err + img_sum
                total_cnt = total_cnt + tf.cast(K, tf.float32)
                return b + 1, total_err, total_cnt

            _, total_err, total_cnt = tf.while_loop(cond_b, body_b, [b, total_err, total_cnt])

        if sample_weight is not None:
            sw = tf.cast(sample_weight, tf.float32)
            total_err *= sw
            total_cnt *= sw

        self.total.assign_add(total_err)
        self.count.assign_add(total_cnt)

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)
