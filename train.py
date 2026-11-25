"""Train B-FOR on a COCO-format dataset (class labels are ignored).

Example:
    python train.py \
        --train-images data/VOC/JPEGImages --train-json data/VOC/voc0712_train_all.json \
        --val-images   data/VOC/JPEGImages --val-json   data/VOC/voc0712_val.json \
        --batch-size 4 --out checkpoints/voc20
"""
import argparse
import os

import tensorflow as tf

from bfor.train_utils import start_training


def parse_args():
    p = argparse.ArgumentParser(description="Train B-FOR (joint object-center + scale-field training).")
    p.add_argument("--train-images", required=True, help="Folder with training images.")
    p.add_argument("--train-json", required=True, help="COCO-format annotation file for training.")
    p.add_argument("--val-images", required=True, help="Folder with validation images.")
    p.add_argument("--val-json", required=True, help="COCO-format annotation file for validation.")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--out", default="./training_checkpoints_joint", help="Checkpoint / log directory.")
    p.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --out.")
    p.add_argument("--scale-loss", choices=["displacement", "l1"], default="displacement",
                   help="displacement = paper scale-field loss (CustomLoss2); l1 = ablation (CustomLoss2L1).")
    return p.parse_args()


def main():
    args = parse_args()
    tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
    os.makedirs(args.out, exist_ok=True)

    model, _ = start_training(
        train_folder=args.train_images,
        train_json=args.train_json,
        val_folder=args.val_images,
        val_json=args.val_json,
        batch_size=args.batch_size,
        epochs=args.epochs,
        resume_from_checkpoint=args.resume,
        checkpoint_dir=args.out,
        scale_loss=args.scale_loss,
    )
    final_path = os.path.join(args.out, "bfor_final.keras")
    model.save(final_path)
    print(f"Saved final model to {final_path}")


if __name__ == "__main__":
    main()
