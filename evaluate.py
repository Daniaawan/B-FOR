"""Class-agnostic COCO-style evaluation (AR@IoU 0.5) of a trained B-FOR model.

Example (VOC20 -> COCO60):
    python evaluate.py --model weights/model_trained_with_voc20.keras \
        --images data/coco/val2017 \
        --ann data/coco/annotations/instances_val2017_no_voc_classagnostic.json \
        --out predictions/voc20_to_coco60.json
"""
import argparse
import os

from bfor.decode import (load_custom_model, print_ar50_breakdown, run_coco_eval,
                         write_coco_results_json_fpn)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate B-FOR with class-agnostic average recall.")
    p.add_argument("--model", required=True, help="Path to a .keras model.")
    p.add_argument("--images", required=True, help="Folder with evaluation images.")
    p.add_argument("--ann", required=True, help="COCO-format ground-truth json (class-agnostic).")
    p.add_argument("--out", default="predictions.json", help="Where to write the detections json.")
    p.add_argument("--per-level-topk", type=int, default=1200)
    p.add_argument("--percentile", type=float, default=60.0, help="Adaptive score threshold per level.")
    p.add_argument("--peak-kernel", type=int, default=9)
    p.add_argument("--min-box-px", type=float, default=4.0)
    p.add_argument("--global-topk", type=int, default=3600)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--max-dets", type=int, default=1000)
    p.add_argument("--skip-inference", action="store_true", help="Only score an existing --out json.")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.skip_inference:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        model = load_custom_model(args.model)
        write_coco_results_json_fpn(
            model=model,
            images_dir=args.images,
            coco_json_path=args.ann,
            out_json=args.out,
            category_id=1,
            per_level_topk=args.per_level_topk,
            percentile=args.percentile,
            peak_kernel=args.peak_kernel,
            min_box_px=args.min_box_px,
            global_topk=args.global_topk,
            iou_thresh=args.nms_iou,
            max_dets=args.max_dets,
            verbose_every=100,
        )

    e = run_coco_eval(gt_json=args.ann, pred_json=args.out, useCats=0,
                      maxDets=(1, 10, 1000), iouThrs=(0.5,))
    print_ar50_breakdown(e, iou=0.5, maxDet=1000)

    e = run_coco_eval(gt_json=args.ann, pred_json=args.out, useCats=0,
                      maxDets=(1, 10, 100), iouThrs=(0.5,))
    print_ar50_breakdown(e, iou=0.5, maxDet=100)


if __name__ == "__main__":
    main()
