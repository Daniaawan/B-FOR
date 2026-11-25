"""Run B-FOR on a single image and save the top detections as an image.

Example:
    python demo.py --model weights/model_trained_with_coco80.keras \
        --image assets/example.jpg --out demo_output.jpg --top 30
"""
import argparse

import cv2

from bfor.decode import draw_boxes, load_custom_model, run_inference_one_image


def parse_args():
    p = argparse.ArgumentParser(description="B-FOR single-image demo.")
    p.add_argument("--model", required=True, help="Path to a .keras model.")
    p.add_argument("--image", required=True, help="Input image.")
    p.add_argument("--out", default="demo_output.jpg", help="Output visualization path.")
    p.add_argument("--top", type=int, default=30, help="Number of top-scoring boxes to draw.")
    return p.parse_args()


def main():
    args = parse_args()
    model = load_custom_model(args.model)
    out = run_inference_one_image(model, args.image, max_dets=args.top)

    vis = draw_boxes(out["image_bgr"], out["boxes_orig"], color=(0, 0, 255), thickness=2)
    cv2.imwrite(args.out, vis)

    print(f"{len(out['boxes_orig'])} boxes (x1, y1, x2, y2, score):")
    for x1, y1, x2, y2, s in out["boxes_orig"]:
        print(f"  {x1:7.1f} {y1:7.1f} {x2:7.1f} {y2:7.1f}  {s:.3f}")
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
