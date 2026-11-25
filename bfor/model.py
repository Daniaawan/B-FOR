"""B-FOR network: ResNet-50 backbone, FPN, and per-level object-center / scale-field heads."""
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Model
from tensorflow.keras.utils import register_keras_serializable


@register_keras_serializable(package="MyLayers")
class FeatureExtractor(layers.Layer):
    def __init__(self, backbone_weights=None, **kwargs):
        super().__init__(**kwargs)
        base_model = tf.keras.applications.ResNet50(
            include_top=False, weights=backbone_weights
        )
        base_model.trainable = True

        layer_names = [
            "conv3_block4_out",  # C3: 80x80
            "conv4_block6_out",  # C4: 40x40
            "conv5_block3_out",  # C5: 20x20
        ]
        outputs = [base_model.get_layer(n).output for n in layer_names]
        self.backbone = Model(inputs=base_model.input, outputs=outputs)

    def call(self, x, training=False):
        return self.backbone(x, training=training)

    def get_config(self):
        return super().get_config()


@register_keras_serializable(package="MyLayers")
class FPN(layers.Layer):
    def __init__(self, out_channels=128, **kwargs):
        super().__init__(**kwargs)

        self.out_channels = out_channels

        self.lat_C3 = layers.Conv2D(out_channels, 1, padding="same")
        self.lat_C4 = layers.Conv2D(out_channels, 1, padding="same")
        self.lat_C5 = layers.Conv2D(out_channels, 1, padding="same")

        self.up2 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")
        self.up3 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")
        self.P3_conv = layers.Conv2D(out_channels, 3, padding="same")
        self.P4_conv = layers.Conv2D(out_channels, 3, padding="same")
        self.P5_conv = layers.Conv2D(out_channels, 3, padding="same")

        self.p4_conv1 = layers.Conv2D(out_channels, 3, padding="same", activation="relu")
        self.p4_conv2 = layers.Conv2D(out_channels, 3, padding="same", activation="relu")
        self.p5_conv1 = layers.Conv2D(out_channels, 3, padding="same", activation="relu")
        self.p5_conv2 = layers.Conv2D(out_channels, 3, padding="same", activation="relu")
        self.p5_conv3 = layers.Conv2D(out_channels, 3, padding="same", activation="relu")
        self.upsample1 = layers.Conv2DTranspose(out_channels, 3, strides=2, padding="same", activation="relu")
        self.upsample2 = layers.Conv2DTranspose(out_channels, 3, strides=2, padding="same", activation="relu")
        self.upsample3 = layers.Conv2DTranspose(out_channels, 3, strides=2, padding="same", activation="relu")

    def call(self, inputs, training=False):
        C3, C4, C5 = inputs  # 28, 14, 7

        L5 = self.lat_C5(C5)
        L4 = self.lat_C4(C4)
        L3 = self.lat_C3(C3)
        P5_td = L5
        P4_td = L4 + self.up2(P5_td)   # 2x upsample
        P3_td = L3 + self.up3(P4_td)   # 2x upsample
        P5 = self.P5_conv(P5_td)
        P4 = self.P4_conv(P4_td)
        P3 = self.P3_conv(P3_td)

        p3 = P3

        p4 = self.p4_conv1(P4)
        p4 = self.upsample1(p4)  # 40->80
        p4 = self.p4_conv2(p4)
        p5 = self.p5_conv1(P5)
        p5 = self.upsample2(p5)  # 20->40
        p5 = self.p5_conv2(p5)
        p5 = self.upsample3(p5)  # 40->80
        p5 = self.p5_conv3(p5)
        return p3, p4, p5

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"out_channels": self.out_channels})
        return cfg


@register_keras_serializable(package="MyLayers")
class HeadBlock(layers.Layer):
    def __init__(self, name_prefix="head", reg_mean=0.0,cov_bias_init = -2.5, **kwargs):
        super().__init__(name=name_prefix, **kwargs)

        self.conv1 = layers.Conv2D(128, 3, padding="same", activation="relu", name=f"{name_prefix}_conv1")
        self.up1   = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu", name=f"{name_prefix}_up1")

        self.skip_up = layers.Conv2DTranspose(92, 3, strides=2, padding="same", activation="relu", name=f"{name_prefix}_skip_up")

        self.norm1 = layers.GroupNormalization(name=f"{name_prefix}_gn1")
        self.conv3 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_conv3")
        self.drop1 = layers.Dropout(0.0, name=f"{name_prefix}_drop1")

        self.conv4 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_conv4")
        self.up3   = layers.Conv2DTranspose(92, 3, strides=2, padding="same", activation="relu", name=f"{name_prefix}_up3")

        self.add1  = layers.Add(name=f"{name_prefix}_add1")
        self.drop2 = layers.Dropout(0.0, name=f"{name_prefix}_drop2")

        self.conv5 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_conv5")
        self.up4   = layers.Conv2DTranspose(92, 3, strides=2, padding="same", activation="relu", name=f"{name_prefix}_up4")
        self.up4_g = layers.Conv2DTranspose(92, 3, strides=2, padding="same", activation="relu", name=f"{name_prefix}_up4_g")
        self.conv6 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_conv6")
        self.conv6_g = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_conv6_g")
        self.g1 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_g1")
        self.gd = layers.Dropout(0.0, name=f"{name_prefix}_gdrop")
        self.g2 = layers.Conv2D(64, 3, padding="same", activation="relu", name=f"{name_prefix}_g2")
        self.g_out = layers.Conv2D(
            1, 1, padding="same", activation="sigmoid",
            kernel_regularizer=regularizers.l2(reg_mean) if reg_mean and reg_mean > 0 else None,
            name=f"{name_prefix}_gaussian"
        )

        self.h8 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_h8")
        self.h9 = layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_h9")
        self.hd = layers.Dropout(0.0, name=f"{name_prefix}_hdrop")
        self.h10= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_h10")
        self.h11= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_h11")
        self.h_out = layers.Conv2D(1, 1, padding="same", activation='relu',
                                    name=f"{name_prefix}_cov_h")

        self.w12= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_w12")
        self.w13= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_w13")
        self.wd = layers.Dropout(0.0, name=f"{name_prefix}_wdrop")
        self.w14= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_w14")
        self.w15= layers.Conv2D(92, 3, padding="same", activation="relu", name=f"{name_prefix}_w15")
        self.w_out = layers.Conv2D(1, 1, padding="same", activation='relu',
                                    name=f"{name_prefix}_cov_w")

    def call(self, x, training=False):
        x = self.conv1(x)
        x = self.up1(x)

        skip = x
        x = self.norm1(x, training=training)
        x = self.conv3(x)
        skip = self.skip_up(skip)

        x = self.drop1(x, training=training)
        x = self.conv4(x)
        x = self.up3(x)

        x = self.add1([x, skip])
        x = self.drop2(x, training=training)

        x = self.conv5(x)
        feat_cov = self.up4(x)
        shared = self.conv6(feat_cov)
        feat_g = self.up4_g(x)
        feat_g = self.conv6_g(feat_g)

        g = self.g1(feat_g)
        g = self.gd(g, training=training)
        g = self.g2(g)
        g = self.g_out(g)

        h = self.h8(shared)
        h = self.h9(h)
        h = self.hd(h, training=False)
        h = self.h10(h)
        h = self.h11(h)
        ch = self.h_out(h)

        w = self.w12(shared)
        w = self.w13(w)
        w = self.wd(w, training=False)
        w = self.w14(w)
        w = self.w15(w)
        cw = self.w_out(w)

        return g, ch, cw


@register_keras_serializable(package="MyLayers")
class CustomFPNModel(tf.keras.Model):
    def __init__(self, out_channels=128, reg_mean=0.0,reduction=None, **kwargs):
        super().__init__(**kwargs)
        self.feature_extractor = FeatureExtractor(backbone_weights=None)
        self.fpn = FPN(out_channels=out_channels)
        self.reduction = reduction

        self.head_P3 = HeadBlock(name_prefix="headP3", reg_mean=reg_mean)
        self.head_P4 = HeadBlock(name_prefix="headP4", reg_mean=reg_mean)
        self.head_P5 = HeadBlock(name_prefix="headP5", reg_mean=reg_mean)

    def call(self, x, training=False):
        C3, C4, C5 = self.feature_extractor(x, training=training)
        P3, P4, P5 = self.fpn((C3, C4, C5), training=training)
        outputs = {}
        g3, ch3, cw3 = self.head_P3(P3, training=training)

        g4, ch4, cw4 = self.head_P4(P4, training=training)

        g5, ch5, cw5 = self.head_P5(P5, training=training)

        outputs["P3"] = {"gaussian": g3, "cov_h": ch3, "cov_w": cw3}
        outputs["P4"] = {"gaussian": g4, "cov_h": ch4, "cov_w": cw4}
        outputs["P5"] = {"gaussian": g5, "cov_h": ch5, "cov_w": cw5}
        return outputs


# ---------------------------------------------------------------------------
# Legacy layers. Not used by CustomFPNModel; kept registered so that older
# .keras checkpoints that reference them can still be deserialized.
# ---------------------------------------------------------------------------
@register_keras_serializable(package="MyLayers")
class SumAndNormalizeLayer(layers.Layer):
    def call(self, x):

        x_exp = tf.exp(x)
        x_sum = tf.reduce_sum(x_exp, axis=[1, 2, 3], keepdims=True)
        normalized_x = tf.math.divide_no_nan(x_exp, x_sum + tf.keras.backend.epsilon())
        return normalized_x


@register_keras_serializable(package="MyLayers")
class SimilarityMatrixLayer(layers.Layer):
    def call(self, x):
        b = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = tf.shape(x)[3]

        f = tf.reshape(x, (b, h * w, c))
        f = tf.nn.l2_normalize(f, axis=-1)
        sim = tf.matmul(f, f, transpose_b=True)  # (b, hw, hw)
        sim = tf.reshape(sim, (b, h, w, h * w))  # (b, h, w, hw)
        return sim
