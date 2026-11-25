"""Joint training loop (object-center + scale-field branches)."""
import datetime
import os
import pickle

import tensorflow as tf

from .config import IMG_SIZE, MAX_BOXES
from .data import count_coco_images, make_dataset_from_coco_generator
from .losses import CustomLoss1, CustomLoss2, CustomLoss2L1
from .metrics import CustomMAE
from .model import CustomFPNModel

img_size = IMG_SIZE
m_boxes = MAX_BOXES


def _history_path(checkpoint_dir):
    return os.path.join(checkpoint_dir, "history.pkl")

def save_history(checkpoint_dir, history):
    with open(_history_path(checkpoint_dir), "wb") as f:
        pickle.dump(history, f)

def load_history(checkpoint_dir):
    p = _history_path(checkpoint_dir)
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


def set_trainable_joint(model: "CustomFPNModel"):

    model.trainable = True
    model.feature_extractor.trainable = True
    model.fpn.trainable = True

    for head in [model.head_P3, model.head_P4, model.head_P5]:
        for layer in [
            head.conv1, head.up1, head.skip_up, head.norm1,
            head.conv3, head.drop1, head.conv4, head.up3, head.add1, head.drop2,
            head.conv5, head.up4, head.up4_g, head.conv6, head.conv6_g,
            head.g1, head.gd, head.g2, head.g_out,head.h8, head.h9, head.hd, head.h10, head.h11,
            head.h_out, head.w12, head.w13, head.wd, head.w14, head.w15, head.w_out
        ]:
            layer.trainable = True


@tf.function(jit_compile=False)
def joint_train_step(
    model,
    optimizer,
    loss_fn_gaussian,
    loss_fn_cov,
    X,
    y,
    lambda_gaussian,
    lambda_cov,
    mae_metric,
    max_grad_norm=None,
):
    with tf.GradientTape() as tape:
        preds = model(X, training=True)

        gaussian_loss = loss_fn_gaussian(y, preds)
        cov_loss = loss_fn_cov(y, preds)
        total_loss = lambda_gaussian * gaussian_loss + lambda_cov * cov_loss

    grads = tape.gradient(total_loss, model.trainable_variables)
    gv = [(g, v) for g, v in zip(grads, model.trainable_variables) if g is not None]

    if gv:
        g_list, v_list = zip(*gv)
        if max_grad_norm is not None:
            g_list, _ = tf.clip_by_global_norm(g_list, max_grad_norm)
        optimizer.apply_gradients(zip(g_list, v_list))

    mae_metric.update_state(y, preds)
    return total_loss, gaussian_loss, cov_loss,grads

@tf.function(jit_compile=False)
def joint_val_step(
    model,
    loss_fn_gaussian,
    loss_fn_cov,
    X,
    y,
    lambda_gaussian,
    lambda_cov,
    mae_metric,
):
    preds = model(X, training=False)

    gaussian_loss = loss_fn_gaussian(y, preds)
    cov_loss = loss_fn_cov(y, preds)
    total_loss = lambda_gaussian * gaussian_loss + lambda_cov * cov_loss

    mae_metric.update_state(y, preds)
    return total_loss, gaussian_loss, cov_loss


def train_model(
    model,
    train_ds,
    val_ds,
    train_steps_per_epoch,
    val_steps_per_epoch,
    epochs,
    lambda_gaussian=1.0,
    lambda_cov=1.0,
    learning_rate=1e-4,
    early_stopping_patience=10,
    reduce_lr_patience=5,
    min_lr=1e-7,
    lr_factor=0.3,
    max_grad_norm=10.0,
    resume_from_checkpoint=True,
    checkpoint_dir="./training_checkpoints_joint",
    scale_loss="displacement",
):
    """Joint training of the object-center and scale-field branches.

    scale_loss: "displacement" (paper, CustomLoss2) or "l1" (ablation, CustomLoss2L1).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    set_trainable_joint(model)

    dummy_input = tf.zeros((1, img_size[0], img_size[1], 3), dtype=tf.float32)
    _ = model(dummy_input, training=False)

    loss_fn_gaussian = CustomLoss1(input_hw=img_size)
    if scale_loss == "displacement":
        loss_fn_cov = CustomLoss2(lambda_diou=0.0, neighborhood_size=9)
    elif scale_loss == "l1":
        loss_fn_cov = CustomLoss2L1(
            img_size=img_size,
            m_boxes=m_boxes,
            lambda_bg=0.2,
            bg_samples=256,
            levels=("P3", "P4", "P5"),
        )
    else:
        raise ValueError("scale_loss must be 'displacement' or 'l1'")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    try:
        optimizer.build(model.trainable_variables)
    except Exception:
        pass

    train_total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
    train_gaussian_loss_tracker = tf.keras.metrics.Mean(name="gaussian_loss")
    train_cov_loss_tracker = tf.keras.metrics.Mean(name="cov_loss")
    train_mae_metric = CustomMAE(name="train_mae")

    val_total_loss_tracker = tf.keras.metrics.Mean(name="val_total_loss")
    val_gaussian_loss_tracker = tf.keras.metrics.Mean(name="val_gaussian_loss")
    val_cov_loss_tracker = tf.keras.metrics.Mean(name="val_cov_loss")
    val_mae_metric = CustomMAE(name="val_mae")

    current_epoch = tf.Variable(0, dtype=tf.int64)
    best_val_loss_var = tf.Variable(float("inf"), dtype=tf.float32)
    patience_counter_var = tf.Variable(0, dtype=tf.int64)
    lr_patience_counter_var = tf.Variable(0, dtype=tf.int64)

    ckpt = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        current_epoch=current_epoch,
        best_val_loss=best_val_loss_var,
        patience_counter=patience_counter_var,
        lr_patience_counter=lr_patience_counter_var,
    )
    manager = tf.train.CheckpointManager(ckpt, checkpoint_dir, max_to_keep=5)

    best_weights_path = os.path.join(checkpoint_dir, "best_joint.weights.h5")

    history = {
        "total_loss": [],
        "gaussian_loss": [],
        "cov_loss": [],
        "val_total_loss": [],
        "val_gaussian_loss": [],
        "val_cov_loss": [],
        "train_mae": [],
        "val_mae": [],
        "learning_rate": [],
    }

    log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    summary_writer = tf.summary.create_file_writer(log_dir)

    if resume_from_checkpoint and manager.latest_checkpoint:
        status = ckpt.restore(manager.latest_checkpoint)
        status.expect_partial()
        print(f"Restored from {manager.latest_checkpoint}")

        loaded_hist = load_history(checkpoint_dir)
        if loaded_hist is not None:
            history = loaded_hist

        print(f"Resuming from epoch {int(current_epoch.numpy())}")
    else:
        print("Initializing from scratch.")

    best_val_loss = float(best_val_loss_var.numpy())
    patience_counter = int(patience_counter_var.numpy())
    lr_patience_counter = int(lr_patience_counter_var.numpy())
    start_epoch = int(current_epoch.numpy())

    model.summary()
    with open(os.path.join(checkpoint_dir, "model_summary_joint.txt"), "w") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))

    for epoch in range(start_epoch, epochs):
        train_total_loss_tracker.reset_state()
        train_gaussian_loss_tracker.reset_state()
        train_cov_loss_tracker.reset_state()
        train_mae_metric.reset_state()

        val_total_loss_tracker.reset_state()
        val_gaussian_loss_tracker.reset_state()
        val_cov_loss_tracker.reset_state()
        val_mae_metric.reset_state()

        print(f"\nEpoch {epoch + 1}/{epochs} (Joint training)")

        prog = tf.keras.utils.Progbar(
            train_steps_per_epoch,
            stateful_metrics=["total_loss", "gaussian_loss", "cov_loss", "train_mae"]
        )

        step_idx = 0
        for X_batch, y_batch in train_ds.take(train_steps_per_epoch):
            total_loss, gaussian_loss, cov_loss, grads = joint_train_step(
                model=model,
                optimizer=optimizer,
                loss_fn_gaussian=loss_fn_gaussian,
                loss_fn_cov=loss_fn_cov,
                X=X_batch,
                y=y_batch,
                lambda_gaussian=lambda_gaussian,
                lambda_cov=lambda_cov,
                mae_metric=train_mae_metric,
                max_grad_norm=max_grad_norm,
            )
            with summary_writer.as_default():
                for grad, var in zip(grads, model.trainable_variables):
                    if grad is not None:
                        tf.summary.histogram(f"grads/{var.name}", grad, step=epoch + 1)

            train_total_loss_tracker.update_state(total_loss)
            train_gaussian_loss_tracker.update_state(gaussian_loss)
            train_cov_loss_tracker.update_state(cov_loss)

            step_idx += 1
            prog.update(step_idx, values=[
                ("total_loss", float(train_total_loss_tracker.result())),
                ("gaussian_loss", float(train_gaussian_loss_tracker.result())),
                ("cov_loss", float(train_cov_loss_tracker.result())),
                ("train_mae", float(train_mae_metric.result())),
            ])

        prog_v = tf.keras.utils.Progbar(
            val_steps_per_epoch,
            stateful_metrics=["val_total_loss", "val_gaussian_loss", "val_cov_loss", "val_mae"]
        )

        step_idx = 0
        for X_val, y_val in val_ds.take(val_steps_per_epoch):
            val_total_loss, val_gaussian_loss, val_cov_loss = joint_val_step(
                model=model,
                loss_fn_gaussian=loss_fn_gaussian,
                loss_fn_cov=loss_fn_cov,
                X=X_val,
                y=y_val,
                lambda_gaussian=lambda_gaussian,
                lambda_cov=lambda_cov,
                mae_metric=val_mae_metric,
            )

            val_total_loss_tracker.update_state(val_total_loss)
            val_gaussian_loss_tracker.update_state(val_gaussian_loss)
            val_cov_loss_tracker.update_state(val_cov_loss)

            step_idx += 1
            prog_v.update(step_idx, values=[
                ("val_total_loss", float(val_total_loss_tracker.result())),
                ("val_gaussian_loss", float(val_gaussian_loss_tracker.result())),
                ("val_cov_loss", float(val_cov_loss_tracker.result())),
                ("val_mae", float(val_mae_metric.result())),
            ])

        with summary_writer.as_default():
            tf.summary.scalar("total_loss", train_total_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("gaussian_loss", train_gaussian_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("cov_loss", train_cov_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("train_mae", train_mae_metric.result(), step=epoch + 1)

            tf.summary.scalar("val_total_loss", val_total_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("val_gaussian_loss", val_gaussian_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("val_cov_loss", val_cov_loss_tracker.result(), step=epoch + 1)
            tf.summary.scalar("val_mae", val_mae_metric.result(), step=epoch + 1)

            tf.summary.scalar("learning_rate", optimizer.learning_rate, step=epoch + 1)

        history["total_loss"].append(float(train_total_loss_tracker.result()))
        history["gaussian_loss"].append(float(train_gaussian_loss_tracker.result()))
        history["cov_loss"].append(float(train_cov_loss_tracker.result()))

        history["val_total_loss"].append(float(val_total_loss_tracker.result()))
        history["val_gaussian_loss"].append(float(val_gaussian_loss_tracker.result()))
        history["val_cov_loss"].append(float(val_cov_loss_tracker.result()))

        history["train_mae"].append(float(train_mae_metric.result()))
        history["val_mae"].append(float(val_mae_metric.result()))
        history["learning_rate"].append(float(optimizer.learning_rate.numpy()))

        current_val_loss = float(val_total_loss_tracker.result())

        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_val_loss_var.assign(current_val_loss)

            patience_counter = 0
            lr_patience_counter = 0
            patience_counter_var.assign(0)
            lr_patience_counter_var.assign(0)

            model.save_weights(best_weights_path)
            print(f"Validation improved. Best val_total_loss = {best_val_loss:.6f}")
        else:
            patience_counter += 1
            lr_patience_counter += 1
            patience_counter_var.assign(patience_counter)
            lr_patience_counter_var.assign(lr_patience_counter)

            if lr_patience_counter >= reduce_lr_patience:
                new_lr = max(float(optimizer.learning_rate.numpy()) * lr_factor, min_lr)
                optimizer.learning_rate.assign(new_lr)
                lr_patience_counter = 0
                lr_patience_counter_var.assign(0)
                print(f"Reducing learning rate to {new_lr:.2e}")

        current_epoch.assign(epoch + 1)
        save_path = manager.save()
        save_history(checkpoint_dir, history)
        print(f"Saved checkpoint: {save_path}")

        model.save(os.path.join(checkpoint_dir, f"joint_model_epoch{epoch + 1}.keras"))

        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch + 1}")
            if os.path.exists(best_weights_path):
                model.load_weights(best_weights_path)
            break

    if os.path.exists(best_weights_path):
        model.load_weights(best_weights_path)

    save_path = manager.save()
    save_history(checkpoint_dir, history)
    print(f"Final checkpoint saved: {save_path}")
    print(f"Available checkpoints: {manager.checkpoints}")

    return history, model


def start_training(
    train_folder, train_json,
    val_folder, val_json,
    batch_size,
    epochs=200,
    resume_from_checkpoint=False,
    checkpoint_dir="./training_checkpoints_joint",
    scale_loss="displacement",
):
    """Build the model and datasets and run joint training with the paper's settings."""
    model = CustomFPNModel(out_channels=128, reg_mean=0.0)

    train_ds = make_dataset_from_coco_generator(
        image_folder=train_folder,
        coco_json_path=train_json,
        batch_size=batch_size,
        shuffle=True,
        image_size=img_size,
        max_bboxes=m_boxes,
    )

    val_ds = make_dataset_from_coco_generator(
        image_folder=val_folder,
        coco_json_path=val_json,
        batch_size=batch_size,
        shuffle=False,
        image_size=img_size,
        max_bboxes=m_boxes,
    )

    train_samples = count_coco_images(train_json, train_folder, require_boxes=False)
    val_samples = count_coco_images(val_json, val_folder, require_boxes=False)

    train_steps = train_samples // batch_size
    val_steps = val_samples // batch_size

    history, model = train_model(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        train_steps_per_epoch=train_steps,
        val_steps_per_epoch=val_steps,
        epochs=epochs,
        lambda_gaussian=1.0,
        lambda_cov=50.0,
        learning_rate=1e-4,
        early_stopping_patience=10,
        reduce_lr_patience=3,
        min_lr=1e-9,
        lr_factor=0.3,
        max_grad_norm=15.0,
        resume_from_checkpoint=resume_from_checkpoint,
        checkpoint_dir=checkpoint_dir,
        scale_loss=scale_loss,
    )
    return model, history
