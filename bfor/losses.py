"""Training objectives for B-FOR.

CustomLoss1  - Region-Supervised Objectness loss with center-consistency term
               (object-center field, Sec. 4.1 of the paper).
CustomLoss2  - Displacement-aware scale-field loss supervised on k x k
               neighbourhoods around the annotated and the predicted center
               (Sec. 4.2, Eqs. 8-12). This is the loss used for the paper results.
CustomLoss2L1 - Ablation: L1 width/height regression at the annotated center
               plus a background penalty on randomly sampled points.
"""
import tensorflow as tf
from tensorflow.keras.utils import register_keras_serializable

from .config import IMG_SIZE, MAX_BOXES

img_size = IMG_SIZE
m_boxes = MAX_BOXES


def scale_boxes_to_level(boxes_lvl, in_hw, lvl_hw):

    boxes_lvl = tf.cast(boxes_lvl, tf.float32)
    H_in, W_in = tf.cast(in_hw[0], tf.float32), tf.cast(in_hw[1], tf.float32)
    H, W = tf.cast(lvl_hw[0], tf.float32), tf.cast(lvl_hw[1], tf.float32)

    sx = W / (W_in + 1e-8)
    sy = H / (H_in + 1e-8)

    x1, y1, x2, y2 = tf.unstack(boxes_lvl, axis=-1)
    x1 = x1 * sx
    x2 = x2 * sx
    y1 = y1 * sy
    y2 = y2 * sy
    return tf.stack([x1, y1, x2, y2], axis=-1)


@register_keras_serializable(package="my_package", name="customloss1")
class CustomLoss1(tf.keras.losses.Loss):
    def __init__(self, name="customloss1", k=5, eps=1e-6,input_hw=img_size,  **kwargs):
        super().__init__(name=name, **kwargs)
        self.k = k
        self.eps = eps
        self.input_hw = input_hw

    def _valid_mask(self, boxes):

        nonzero = tf.reduce_sum(tf.abs(boxes), axis=-1) > 0
        proper  = tf.logical_and(boxes[:,2] > boxes[:,0], boxes[:,3] > boxes[:,1])
        return tf.logical_and(nonzero, proper)

    def _quantize_and_clip(self, box, H, W):
        x1, y1, x2, y2 = tf.unstack(tf.cast(box, tf.float32))
        x1i = tf.clip_by_value(tf.cast(tf.floor(x1), tf.int32), 0, W-1)
        y1i = tf.clip_by_value(tf.cast(tf.floor(y1), tf.int32), 0, H-1)
        w   = tf.cast(tf.maximum(x2 - x1, 1.0), tf.int32)
        h   = tf.cast(tf.maximum(y2 - y1, 1.0), tf.int32)
        w   = tf.minimum(w, W - x1i)
        h   = tf.minimum(h, H - y1i)
        return x1i, y1i, w, h

    def _gaussian2d(self, cx, cy, sx, sy, h, w):
        xs = tf.range(w, dtype=tf.float32)
        ys = tf.range(h, dtype=tf.float32)
        xx, yy = tf.meshgrid(xs, ys)
        g = tf.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2 + self.eps) +
                     ((yy - cy) ** 2) / (2.0 * sy ** 2 + self.eps)))
        return g[..., None]  # (h,w,1)

    def _gt_gaussian_for_hw(self, h, w):
        cx = (tf.cast(w, tf.float32) - 1.0) * 0.5
        cy = (tf.cast(h, tf.float32) - 1.0) * 0.5
        sx = tf.maximum(tf.cast(w, tf.float32) / self.k, 1.0)
        sy = tf.maximum(tf.cast(h, tf.float32) / self.k, 1.0)
        return self._gaussian2d(cx, cy, sx, sy, h, w)

    def _softargmax2d(self, heat):

        h = tf.shape(heat)[0]
        w = tf.shape(heat)[1]
        hm = tf.squeeze(heat, axis=-1)
        hm = hm / (tf.reduce_sum(hm) + self.eps)

        xs = tf.cast(tf.range(w), tf.float32)
        ys = tf.cast(tf.range(h), tf.float32)
        xx, yy = tf.meshgrid(xs, ys)

        cx = tf.reduce_sum(xx * hm)
        cy = tf.reduce_sum(yy * hm)
        return cx, cy

    def ce(self, y_true, y_pred):
        y_true = tf.clip_by_value(y_true, 0.0, 1.0)
        y_pred = tf.clip_by_value(y_pred, 0.0, 1.0)
        return tf.reduce_mean(
            -(y_true * tf.math.log(y_pred + self.eps) +
              (1.0 - y_true) * tf.math.log(1.0 - y_pred + self.eps))
        )

    def _per_image_loss(self, pred_map, boxes):
        H = tf.shape(pred_map)[0]
        W = tf.shape(pred_map)[1]
        mask = self._valid_mask(boxes)
        vboxes = tf.boolean_mask(boxes, mask)
        n = tf.shape(vboxes)[0]

        def no_boxes():
            return tf.constant(0.0, tf.float32)

        def yes_boxes():
            def process_box(box):
                x1, y1, w, h = self._quantize_and_clip(box, H, W)
                gt = self._gt_gaussian_for_hw(h, w)
                pr = tf.image.crop_to_bounding_box(pred_map, y1, x1, h, w)

                bce = self.ce(gt, pr)

                gt_norm = gt / (tf.reduce_sum(gt) + self.eps)
                pr_norm = pr / (tf.reduce_sum(pr) + self.eps)

                gcx, gcy = self._softargmax2d(gt_norm)
                pcx, pcy = self._softargmax2d(pr_norm)

                dist2 = (gcx - pcx) ** 2 + (gcy - pcy) ** 2
                area = tf.cast(h * w, tf.float32)
                center_term = dist2 / tf.maximum(area, 1.0)

                return bce + center_term

            losses = tf.map_fn(
                process_box,
                vboxes,
                fn_output_signature=tf.float32,
                parallel_iterations=1
            )
            return tf.reduce_mean(losses)

        return tf.cond(tf.shape(vboxes)[0] > 0, yes_boxes, no_boxes)

    def _count_valid_in_batch(self, boxes_lvl):

        boxes_lvl = tf.cast(boxes_lvl, tf.float32)

        x1 = boxes_lvl[..., 0]
        y1 = boxes_lvl[..., 1]
        x2 = boxes_lvl[..., 2]
        y2 = boxes_lvl[..., 3]

        nonzero = tf.reduce_sum(tf.abs(boxes_lvl), axis=-1) > 0
        proper  = tf.logical_and(x2 > x1, y2 > y1)
        valid   = tf.logical_and(nonzero, proper)  # (B,M)

        return tf.cast(tf.reduce_sum(tf.cast(valid, tf.int32)), tf.float32)

    def call(self, y_true, y_pred):
        levels = ["P3", "P4", "P5"]

        def process_level(lvl):
            boxes_lvl = tf.cast(y_true[lvl], tf.float32)
            pred_lvl  = tf.cast(y_pred[lvl]["gaussian"], tf.float32)
            def process_image(args):
                pred, boxes = args
                return self._per_image_loss(pred, boxes)

            losses = tf.map_fn(
                process_image,
                (pred_lvl, boxes_lvl),
                fn_output_signature=tf.float32,
                parallel_iterations=1
            )

            lvl_loss = tf.reduce_mean(losses)
            count    = self._count_valid_in_batch(boxes_lvl)  # scalar >= 0
            return lvl_loss, count

        total = tf.constant(0.0, tf.float32)
        denom = tf.constant(0.0, tf.float32)

        for lvl in levels:
            lvl_loss, cnt = process_level(lvl)
            total += lvl_loss * cnt
            denom += cnt

        return tf.where(denom > 0.0, total / (denom + self.eps), 0.0)
    def get_config(self):
        config = super().get_config()
        config.update({

            "reduction": self.reduction,
        })
        return config


@register_keras_serializable(package="my_package", name="custom_loss_cov")
class CustomLoss2(tf.keras.losses.Loss):
    def __init__(self, reduction='none', name='custom_loss_cov',
                 lambda_diou=0.0,
                 neighborhood_size=9,
                 eps=1e-5,
                 levels=("P3", "P4", "P5"),
                 **kwargs):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.image_size = tf.constant(img_size)
        self.eps = eps
        self.lambda_diou = float(lambda_diou)
        self.neighborhood_size = int(neighborhood_size)
        self.levels = tuple(levels)

    def compute_diou_loss(self, pred_boxes, gt_boxes, eps=1e-7):
        pw = tf.maximum(pred_boxes[:, 2] - pred_boxes[:, 0], 0.0)
        ph = tf.maximum(pred_boxes[:, 3] - pred_boxes[:, 1], 0.0)
        gw = tf.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 0.0)
        gh = tf.maximum(gt_boxes[:, 3] - gt_boxes[:, 1], 0.0)

        p_area = pw * ph
        g_area = gw * gh

        ix1 = tf.maximum(pred_boxes[:, 0], gt_boxes[:, 0])
        iy1 = tf.maximum(pred_boxes[:, 1], gt_boxes[:, 1])
        ix2 = tf.minimum(pred_boxes[:, 2], gt_boxes[:, 2])
        iy2 = tf.minimum(pred_boxes[:, 3], gt_boxes[:, 3])

        iw = tf.maximum(ix2 - ix1, 0.0)
        ih = tf.maximum(iy2 - iy1, 0.0)
        inter = iw * ih

        union = p_area + g_area - inter + eps
        iou = inter / union

        pcx = 0.5 * (pred_boxes[:, 0] + pred_boxes[:, 2])
        pcy = 0.5 * (pred_boxes[:, 1] + pred_boxes[:, 3])
        gcx = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2])
        gcy = 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3])

        rho2 = tf.square(pcx - gcx) + tf.square(pcy - gcy)

        ex1 = tf.minimum(pred_boxes[:, 0], gt_boxes[:, 0])
        ey1 = tf.minimum(pred_boxes[:, 1], gt_boxes[:, 1])
        ex2 = tf.maximum(pred_boxes[:, 2], gt_boxes[:, 2])
        ey2 = tf.maximum(pred_boxes[:, 3], gt_boxes[:, 3])

        cw = tf.maximum(ex2 - ex1, 0.0)
        ch = tf.maximum(ey2 - ey1, 0.0)
        c2 = tf.square(cw) + tf.square(ch) + eps

        diou = iou - (rho2 / c2)
        return 1.0 - diou

    def _find_peak_in_bbox(self, pred_gaussian, boxes_normalized, batch_indices):

        height = tf.shape(pred_gaussian)[1]
        width  = tf.shape(pred_gaussian)[2]

        y_coords, x_coords = tf.meshgrid(
            tf.range(height, dtype=tf.float32) / tf.cast(height, tf.float32),
            tf.range(width,  dtype=tf.float32) / tf.cast(width,  tf.float32),
            indexing='ij'
        )

        kernel = tf.constant([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]], tf.float32)
        kernel = kernel / tf.reduce_sum(kernel)
        kernel = tf.reshape(kernel, [3,3,1,1])

        def single_peak(args):
            b, box = args[0], args[1]
            xmin, ymin, xmax, ymax = box[0], box[1], box[2], box[3]

            mask = tf.logical_and(
                tf.logical_and(y_coords >= ymin, y_coords <= ymax),
                tf.logical_and(x_coords >= xmin, x_coords <= xmax)
            )

            g = pred_gaussian[b, :, :, 0]
            g_mask = tf.where(mask, g, tf.constant(-1e9, g.dtype))

            g_sm = tf.nn.conv2d(g_mask[None,:,:,None], kernel, 1, "SAME")[0,:,:,0]

            flat = tf.reshape(g_sm, [-1])
            w = tf.nn.softmax(flat)

            pix = tf.range(tf.size(flat), dtype=tf.float32)
            py = pix // tf.cast(width, tf.float32)
            px = pix %  tf.cast(width, tf.float32)

            peak_y_px = tf.reduce_sum(w * py)
            peak_x_px = tf.reduce_sum(w * px)

            peak_y_norm = peak_y_px / tf.cast(height, tf.float32)
            peak_x_norm = peak_x_px / tf.cast(width,  tf.float32)

            out_y = tf.stack([peak_y_norm, peak_y_px])
            out_x = tf.stack([peak_x_norm, peak_x_px])
            return tf.stack([out_y, out_x], axis=0)  # (2,2)

        elems = (batch_indices, boxes_normalized)
        peaks = tf.map_fn(
            single_peak,
            elems,
            fn_output_signature=tf.float32
        )

        py = peaks[:, 0, :]  # (N,2)
        px = peaks[:, 1, :]  # (N,2)
        return py, px

    def _extract_neighborhood_values(self, pred_tensor, center_y_px, center_x_px, batch_indices):

        H = tf.shape(pred_tensor)[1]
        W = tf.shape(pred_tensor)[2]

        k = self.neighborhood_size
        half = k // 2
        offsets = tf.range(-half, half + 1, dtype=tf.int32)
        dy, dx = tf.meshgrid(offsets, offsets, indexing='ij')
        dy = tf.reshape(dy, [-1])
        dx = tf.reshape(dx, [-1])

        cy = tf.cast(tf.round(center_y_px), tf.int32)
        cx = tf.cast(tf.round(center_x_px), tf.int32)

        def single_patch(args):
            b, y, x = args[0], args[1], args[2]
            ay = tf.clip_by_value(y + dy, 0, H - 1)
            ax = tf.clip_by_value(x + dx, 0, W - 1)
            idx = tf.stack([tf.ones_like(ay) * b, ay, ax], axis=1)  # (k*k,3)
            patch = tf.gather_nd(pred_tensor, idx)
            return tf.reshape(patch, [k, k])

        elems = (batch_indices, cy, cx)
        patches = tf.map_fn(single_patch, elems, fn_output_signature=tf.float32)  # (N,k,k)
        return patches
    def _compute_neighborhood_loss_direct(self, center_y_px, center_x_px,
                                          pred_h_nb, pred_w_nb,
                                          boxes_norm, cx_norm, cy_norm,
                                          bw_norm, bh_norm,
                                          feat_h, feat_w):

        k = self.neighborhood_size
        half = k // 2

        off_y = tf.range(-half, half + 1, dtype=tf.float32) / tf.cast(feat_h, tf.float32)
        off_x = tf.range(-half, half + 1, dtype=tf.float32) / tf.cast(feat_w, tf.float32)
        dy, dx = tf.meshgrid(off_y, off_x, indexing='ij')
        dy = tf.reshape(dy, [1, k, k])
        dx = tf.reshape(dx, [1, k, k])

        cy = tf.reshape(center_y_px / tf.cast(feat_h, tf.float32), [-1, 1, 1])
        cx = tf.reshape(center_x_px / tf.cast(feat_w, tf.float32), [-1, 1, 1])

        px_y = cy + dy
        px_x = cx + dx

        cx_norm = tf.reshape(cx_norm, [-1, 1, 1])
        cy_norm = tf.reshape(cy_norm, [-1, 1, 1])
        bw = tf.reshape(bw_norm, [-1, 1, 1])
        bh = tf.reshape(bh_norm, [-1, 1, 1])

        ideal_w = tf.clip_by_value(bw + 2.0 * tf.abs(px_x - cx_norm), 0.0, 1.0)
        ideal_h = tf.clip_by_value(bh + 2.0 * tf.abs(px_y - cy_norm), 0.0, 1.0)

        w_loss = 0.5 * tf.abs(pred_w_nb - ideal_w)
        h_loss = 0.5 * tf.abs(pred_h_nb - ideal_h)

        return tf.reduce_mean(w_loss + h_loss, axis=[1, 2])  # (N,)

    def _loss_single_level(self, y_true_level, y_pred_level):
        gaussian_pred = y_pred_level["gaussian"]
        cov_h = y_pred_level["cov_h"]
        cov_w = y_pred_level["cov_w"]
        boxes_px = tf.reshape(y_true_level, (-1, m_boxes , 4))
        boxes_px = tf.cast(boxes_px, tf.float32)
        B = tf.shape(boxes_px)[0]
        feat_h = tf.shape(gaussian_pred)[1]
        feat_w = tf.shape(gaussian_pred)[2]

        boxes_flat = tf.reshape(boxes_px, [-1, 4])
        batch_idx = tf.repeat(tf.range(B), tf.shape(boxes_px)[1])

        valid = tf.logical_and(
            tf.reduce_sum(tf.abs(boxes_flat), axis=1) > 0,
            tf.logical_and(boxes_flat[:,2] > boxes_flat[:,0],
                           boxes_flat[:,3] > boxes_flat[:,1])
        )
        vidx = tf.where(valid)[:, 0]

        def no_boxes():
            return tf.constant(0.0, tf.float32), tf.constant(0.0, tf.float32)

        def has_boxes():
            vb = tf.gather(batch_idx, vidx)          # (N,)
            vbox_px = tf.gather(boxes_flat, vidx)    # (N,4)

            H_img = tf.cast(self.image_size[1], tf.float32)
            W_img = tf.cast(self.image_size[0], tf.float32)

            vbox_norm = tf.stack([
                vbox_px[:,0] / W_img,  # xmin
                vbox_px[:,1] / H_img,  # ymin
                vbox_px[:,2] / W_img,  # xmax
                vbox_px[:,3] / H_img   # ymax
            ], axis=1)

            cx = 0.5 * (vbox_norm[:,0] + vbox_norm[:,2])
            cy = 0.5 * (vbox_norm[:,1] + vbox_norm[:,3])
            bw = tf.maximum(vbox_norm[:,2] - vbox_norm[:,0], 1e-6)
            bh = tf.maximum(vbox_norm[:,3] - vbox_norm[:,1], 1e-6)

            py, px = self._find_peak_in_bbox(gaussian_pred, vbox_norm, vb)
            peak_y_norm, peak_y_px = py[:,0], py[:,1]
            peak_x_norm, peak_x_px = px[:,0], px[:,1]

            h_map = tf.squeeze(cov_h, axis=-1)
            w_map = tf.squeeze(cov_w, axis=-1)

            gather_idx = tf.stack([vb,
                                   tf.cast(tf.round(peak_y_px), tf.int32),
                                   tf.cast(tf.round(peak_x_px), tf.int32)], axis=1)

            h_at_peak = tf.gather_nd(h_map, gather_idx)
            w_at_peak = tf.gather_nd(w_map, gather_idx)

            H_img = tf.cast(self.image_size[1], tf.float32)
            W_img = tf.cast(self.image_size[0], tf.float32)

            h_nb_peak = self._extract_neighborhood_values(h_map, peak_y_px, peak_x_px, vb)
            w_nb_peak = self._extract_neighborhood_values(w_map, peak_y_px, peak_x_px, vb)

            center_y_px = cy * tf.cast(feat_h, tf.float32)
            center_x_px = cx * tf.cast(feat_w, tf.float32)

            h_nb_ctr = self._extract_neighborhood_values(h_map, center_y_px, center_x_px, vb)
            w_nb_ctr = self._extract_neighborhood_values(w_map, center_y_px, center_x_px, vb)

            peak_loss = self._compute_neighborhood_loss_direct(
            peak_y_px, peak_x_px, h_nb_peak, w_nb_peak,
            vbox_norm, cx, cy, bw, bh,feat_h=feat_h, feat_w=feat_w
        )
            center_loss = self._compute_neighborhood_loss_direct(
                center_y_px, center_x_px, h_nb_ctr, w_nb_ctr,
                vbox_norm, cx, cy, bw, bh,
                feat_h=feat_h, feat_w=feat_w
            )

            per_box = center_loss + peak_loss

            per_img = tf.scatter_nd(tf.expand_dims(vb, 1), per_box, [B])
            counts = tf.math.unsorted_segment_sum(tf.ones_like(vb, dtype=tf.float32), vb, B)
            per_img = tf.where(counts > 0, per_img / (counts + self.eps), 0.0)

            img_has = tf.cast(counts > 0, tf.float32)
            loss = tf.reduce_sum(per_img) / (tf.reduce_sum(img_has) + self.eps)
            has_any = tf.reduce_max(img_has)
            return loss, has_any

        return tf.cond(tf.size(vidx) > 0, has_boxes, no_boxes)

    def call(self, y_true, y_pred):
        total = tf.constant(0.0, tf.float32)
        denom = tf.constant(0.0, tf.float32)
        for lvl in self.levels:
            if (lvl not in y_true) or (lvl not in y_pred):
                continue
            loss_lvl, has_any = self._loss_single_level(y_true[lvl], y_pred[lvl])
            total += loss_lvl
            denom += has_any
        cov_loss = tf.where(denom > 0.0, total / (denom + self.eps), 0.0)
        return cov_loss

    def get_config(self):
        config = super().get_config()
        config.update({
            'reduction': self.reduction,
            'lambda_diou': self.lambda_diou,
            'neighborhood_size': self.neighborhood_size,
            'eps': self.eps,
            'levels': self.levels,
        })
        return config

    @classmethod
    def from_config(cls, config):
        reduction = config.get('reduction', 'none')
        return cls(
            reduction=reduction,
            lambda_diou=config.get('lambda_diou', 0.0),
            neighborhood_size=config.get('neighborhood_size', 9),
            eps=config.get('eps', 1e-5),
            levels=tuple(config.get('levels', ("P3","P4","P5"))),
        )


@tf.keras.utils.register_keras_serializable(package="my_package", name="l1_hw_from_boxes_bg")
class CustomLoss2L1(tf.keras.losses.Loss):
    """
    y_true[lvl]: boxes tensor (B, m_boxes*4) or (B, m_boxes, 4) in PIXELS: [xmin,ymin,xmax,ymax]
    y_pred[lvl]: dict with keys "cov_h", "cov_w" (and maybe "gaussian" but ignored here)

    Loss:
      - Foreground: L1( pred(cov_h/cov_w at GT center) - GT(h/w normalized) )
      - Background: sample random pixels outside all GT boxes and penalize L1(pred - 0)
    """
    def __init__(self,
                 reduction="none",
                 name="l1_hw_from_boxes_bg",
                 img_size=img_size,          # (W,H) or (width,height) – must match your code usage
                 m_boxes=m_boxes,
                 levels=("P3", "P4", "P5"),
                 lambda_bg=0.1,
                 bg_samples=256,
                 eps=1e-6,
                 **kwargs):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.image_size = tf.constant(img_size, dtype=tf.int32)  # (W,H)
        self.m_boxes = int(m_boxes)
        self.levels = tuple(levels)
        self.lambda_bg = float(lambda_bg)
        self.bg_samples = int(bg_samples)
        self.eps = float(eps)

    def _boxes_to_norm(self, boxes_px):
        """boxes_px: (N,4) in pixels -> normalized to [0,1] using image size (W,H)"""
        W = tf.cast(self.image_size[0], tf.float32)
        H = tf.cast(self.image_size[1], tf.float32)
        xmin = boxes_px[:, 0] / W
        ymin = boxes_px[:, 1] / H
        xmax = boxes_px[:, 2] / W
        ymax = boxes_px[:, 3] / H
        return tf.stack([xmin, ymin, xmax, ymax], axis=1)

    def _gather_at_centers(self, pred_map, cx_norm, cy_norm, batch_ids):
        """
        pred_map: (B,Hf,Wf)
        cx_norm, cy_norm: (N,) float
        batch_ids: (N,) int32 or int64
        """
        pred_map = tf.convert_to_tensor(pred_map)

        Hf = tf.shape(pred_map)[1]
        Wf = tf.shape(pred_map)[2]

        batch_ids = tf.cast(batch_ids, tf.int32)

        y = tf.cast(tf.round(cy_norm * tf.cast(Hf - 1, tf.float32)), tf.int32)
        x = tf.cast(tf.round(cx_norm * tf.cast(Wf - 1, tf.float32)), tf.int32)

        idx = tf.stack([batch_ids, y, x], axis=1)  # all int32 now
        return tf.gather_nd(pred_map, idx)
    def _sample_background_points(self, B, Hf, Wf, boxes_norm_by_img):
        """
        Sample background points on feature grid (B, S) that are outside all GT boxes.
        Returns:
          batch_ids_bg: (M,)
          x_norm_bg, y_norm_bg: (M,)
        Note: This uses rejection via masking; if images are crowded you may get fewer points.
        """
        S = self.bg_samples

        ys = tf.random.uniform([B, S], minval=0, maxval=Hf, dtype=tf.int32)
        xs = tf.random.uniform([B, S], minval=0, maxval=Wf, dtype=tf.int32)

        y_norm = tf.cast(ys, tf.float32) / tf.cast(Hf, tf.float32)
        x_norm = tf.cast(xs, tf.float32) / tf.cast(Wf, tf.float32)

        def per_image(args):
            b, xnb, ynb, bboxes = args  # b scalar, xnb(S), ynb(S), bboxes(Mi,4) normalized
            def no_box():
                inside = tf.zeros([S], dtype=tf.bool)
                return inside

            def has_box():
                xmin = bboxes[:, 0:1]  # (Mi,1)
                ymin = bboxes[:, 1:1+1]
                xmax = bboxes[:, 2:3]
                ymax = bboxes[:, 3:4]

                xs_ = xnb[None, :]
                ys_ = ynb[None, :]

                inside_each = tf.logical_and(
                    tf.logical_and(xs_ >= xmin, xs_ <= xmax),
                    tf.logical_and(ys_ >= ymin, ys_ <= ymax),
                )  # (Mi,S)

                inside_any = tf.reduce_any(inside_each, axis=0)  # (S,)
                return inside_any

            return tf.cond(tf.shape(bboxes)[0] > 0, has_box, no_box)

        batch_ids = tf.range(B, dtype=tf.int32)
        inside = tf.map_fn(
            per_image,
            (batch_ids, x_norm, y_norm, boxes_norm_by_img),
            fn_output_signature=tf.bool
        )  # (B,S)

        bg_mask = tf.logical_not(inside)  # (B,S)
        bg_idx = tf.where(bg_mask)  # (M,2) -> [b, s]
        b_sel = bg_idx[:, 0]
        s_sel = bg_idx[:, 1]

        x_sel = tf.gather_nd(x_norm, bg_idx)
        y_sel = tf.gather_nd(y_norm, bg_idx)
        return b_sel, x_sel, y_sel

    def _loss_single_level(self, y_true_level, y_pred_level):
        h_map = tf.squeeze(tf.cast(y_pred_level["cov_h"], tf.float32), axis=-1)  # (B,Hf,Wf)
        w_map = tf.squeeze(tf.cast(y_pred_level["cov_w"], tf.float32), axis=-1)

        boxes_px = tf.cast(tf.reshape(y_true_level, (-1, self.m_boxes, 4)), tf.float32)
        B = tf.shape(boxes_px)[0]

        boxes_flat = tf.reshape(boxes_px, [-1, 4])  # (B*m,4)
        batch_ids_flat = tf.repeat(tf.range(B, dtype=tf.int32), self.m_boxes)

        valid = tf.logical_and(
            tf.reduce_sum(tf.abs(boxes_flat), axis=1) > 0.0,
            tf.logical_and(boxes_flat[:, 2] > boxes_flat[:, 0],
                           boxes_flat[:, 3] > boxes_flat[:, 1])
        )
        vidx = tf.where(valid)[:, 0]

        def no_boxes():
            return tf.constant(0.0, tf.float32), tf.constant(0.0, tf.float32)

        def has_boxes():
            vb = tf.gather(batch_ids_flat, vidx)     # (N,)
            vbox_px = tf.gather(boxes_flat, vidx)    # (N,4)
            vbox_norm = self._boxes_to_norm(vbox_px)

            bw = tf.maximum(vbox_norm[:, 2] - vbox_norm[:, 0], 1e-6)
            bh = tf.maximum(vbox_norm[:, 3] - vbox_norm[:, 1], 1e-6)

            cx = 0.5 * (vbox_norm[:, 0] + vbox_norm[:, 2])
            cy = 0.5 * (vbox_norm[:, 1] + vbox_norm[:, 3])

            ph = self._gather_at_centers(h_map, cx, cy, vb)
            pw = self._gather_at_centers(w_map, cx, cy, vb)

            fg_l1 = tf.abs(ph - bh) + tf.abs(pw - bw)  # (N,)

            per_img_sum = tf.scatter_nd(tf.expand_dims(vb, 1), fg_l1, [B])
            counts = tf.math.unsorted_segment_sum(tf.ones_like(vb, tf.float32), vb, B)
            fg_per_img = tf.where(counts > 0, per_img_sum / (counts + self.eps), 0.0)
            fg_loss = tf.reduce_sum(fg_per_img) / (tf.reduce_sum(tf.cast(counts > 0, tf.float32)) + self.eps)

            vbox_by_img = tf.RaggedTensor.from_value_rowids(vbox_norm, vb, nrows=B)  # (B, None, 4)

            Hf = tf.shape(h_map)[1]
            Wf = tf.shape(h_map)[2]
            b_bg, x_bg, y_bg = self._sample_background_points(B, Hf, Wf, vbox_by_img)

            def bg_term():
                ph_bg = self._gather_at_centers(h_map, x_bg, y_bg, b_bg)
                pw_bg = self._gather_at_centers(w_map, x_bg, y_bg, b_bg)
                return tf.reduce_mean(tf.abs(ph_bg) + tf.abs(pw_bg))

            bg_loss = tf.cond(tf.size(b_bg) > 0, bg_term, lambda: tf.constant(0.0, tf.float32))

            total = fg_loss + self.lambda_bg * bg_loss
            has_any = tf.constant(1.0, tf.float32)
            return total, has_any

        return tf.cond(tf.size(vidx) > 0, has_boxes, no_boxes)

    def call(self, y_true, y_pred):
        total = tf.constant(0.0, tf.float32)
        denom = tf.constant(0.0, tf.float32)

        for lvl in self.levels:
            if lvl not in y_true or lvl not in y_pred:
                continue
            loss_lvl, has_any = self._loss_single_level(y_true[lvl], y_pred[lvl])
            total += loss_lvl
            denom += has_any

        return tf.where(denom > 0.0, total / (denom + self.eps), 0.0)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "img_size": tuple(int(x) for x in self.image_size.numpy()),
            "m_boxes": self.m_boxes,
            "levels": self.levels,
            "lambda_bg": self.lambda_bg,
            "bg_samples": self.bg_samples,
            "eps": self.eps,
        })
        return cfg
