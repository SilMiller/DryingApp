import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import svd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
import seaborn as sbn
import scipy 
from sklearn.base import TransformerMixin
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from typing import Optional, Tuple

# Custom layers for Tensorflow model (regressor)

register_keras_serializable = tf.keras.utils.register_keras_serializable

@register_keras_serializable(package="rom")
class PositionalEmbedding(tf.keras.layers.Layer):
    """Learned absolute positional embeddings for a fixed max length (seq_len)."""
    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        self.pos_emb = self.add_weight(
            name="pos_emb",
            shape=(seq_len, d_model),
            initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )

    def call(self, x):
        # x: [B, T, d_model]
        T = tf.shape(x)[1]
        return x + self.pos_emb[:T]
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg

@register_keras_serializable(package="rom")
class ContinuousTokenProjection(tf.keras.layers.Layer):
    """Projects continuous 8‑D tokens → d_model per time step, with LN+Dropout."""
    def __init__(self, d_model: int, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.dropout = float(dropout)
        self.proj = tf.keras.layers.Dense(self.d_model)
        self.ln = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop = tf.keras.layers.Dropout(self.dropout)

    def call(self, x, training=None):
        # x: [B, T, in_dim]
        y = self.proj(x)
        y = self.ln(y)
        return self.drop(y, training=training)
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"d_model": self.d_model, "dropout": self.dropout})
        return cfg

@register_keras_serializable(package="rom")        
class FeedForward(tf.keras.layers.Layer):
    def __init__(self, d_model: int, mlp_mult: int = 4, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.mlp_mult = int(mlp_mult)
        self.dropout = float(dropout)
        d_hidden = self.d_model * self.mlp_mult
        self.ln = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.fc1 = tf.keras.layers.Dense(d_hidden, activation=tf.keras.activations.gelu)
        self.drop1 = tf.keras.layers.Dropout(self.dropout)
        self.fc2 = tf.keras.layers.Dense(self.d_model)
        self.drop2 = tf.keras.layers.Dropout(self.dropout)

    def call(self, x, training=None):
        y = self.ln(x)
        y = self.fc1(y)
        y = self.drop1(y, training=training)
        y = self.fc2(y)
        y = self.drop2(y, training=training)
        return x + y
    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "d_model": self.d_model,
            "mlp_mult": self.mlp_mult,
            "dropout": self.dropout,
        })
        return cfg
        
@register_keras_serializable(package="rom")
class EncoderBlock(tf.keras.layers.Layer):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, mlp_mult: int = 4,causal=False, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.mlp_mult = int(mlp_mult)
        self.causal=causal
        self.ln_attn = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout,
        )
        self.drop_attn = tf.keras.layers.Dropout(self.dropout)
        self.ffn = FeedForward(self.d_model, mlp_mult=self.mlp_mult, dropout=self.dropout)

    def call(self, x, training=None, mask: Optional[tf.Tensor] = None):
        # x: [B, T, d_model]
        y = self.ln_attn(x)
        y = self.mha(y, y, attention_mask=mask, training=training,use_causal_mask=self.causal)
        y = self.drop_attn(y, training=training)
        x = x + y
        x = self.ffn(x, training=training)
        return x
    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "mlp_mult": self.mlp_mult,
            "causal": self.causal
        })
        return cfg
@register_keras_serializable(package="rom")
class WeightedCombinedLoss(tf.keras.losses.Loss):
    def __init__(self, mse_weight=5*0.2, mape_weight=1e-4*0.2, mae_weight=1.0*0.6, name="weighted_combined_loss",reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE):
        super().__init__(name=name)
        self.mse = tf.keras.losses.MeanSquaredError()
        self.mape = tf.keras.losses.MeanAbsolutePercentageError()
        self.mae = tf.keras.losses.MeanAbsoluteError()
        self.mse_weight = mse_weight
        self.mape_weight = mape_weight
        self.mae_weight = mae_weight

    def call(self, y_true, y_pred):
        return (self.mae_weight * self.mae(y_true, y_pred) +
                self.mape_weight * self.mape(y_true, y_pred) +
                self.mse_weight * self.mse(y_true, y_pred))
    def get_config(self):
        config = super().get_config()
        config.update({
            "mse_weight": self.mse_weight,
            "mape_weight": self.mape_weight,
            "mae_weight": self.mae_weight,
        })
        return config
@tf.keras.utils.register_keras_serializable(package="rom") 
class DisplacementBoundaryConstraints(tf.keras.layers.Layer):
    def __init__(self,
                 zero_ux_w0_weight: float = 0.0,
                 zero_uy_h0_weight: float = 0.0,
                 tv_right_weight: float = 0.0,
                 tv_bottom_weight: float = 0.0,
                 name: str = "disp_boundary_constraints",
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.zero_ux_w0_weight = float(zero_ux_w0_weight)
        self.zero_uy_h0_weight = float(zero_uy_h0_weight)
        self.tv_right_weight   = float(tv_right_weight)
        self.tv_bottom_weight  = float(tv_bottom_weight)
        # Metric trackers (will be auto-collected by the Model)
        self.zero_ux_w0 = tf.keras.metrics.Mean(name="zero_ux_w0")
        self.zero_uy_h0 = tf.keras.metrics.Mean(name="zero_uy_h0")
        self.tv_right   = tf.keras.metrics.Mean(name="tv_right")
        self.tv_bottom  = tf.keras.metrics.Mean(name="tv_bottom")

    def build(self, input_shape):
        self.input_spec = tf.keras.layers.InputSpec(ndim=4)  # (B,H,W,C)
        super().build(input_shape)

    def call(self, y_pred):
        # y_pred: (B, H, W, 2)
        eps = tf.constant(1e-6, dtype=y_pred.dtype)
        shape = tf.shape(y_pred)
        H, W = shape[1], shape[2]

        # 1) Zero constraints
        if self.zero_ux_w0_weight > 0.0:
            ux_left = y_pred[:, :, 0:1, 0]  # (B,H,1)
            term = tf.reduce_mean(tf.square(ux_left))
            self.add_loss(self.zero_ux_w0_weight * term)
            self.zero_ux_w0.update_state(term)

        if self.zero_uy_h0_weight > 0.0:
            uy_top = y_pred[:, 0:1, :, 1]   # (B,1,W)
            term = tf.reduce_mean(tf.square(uy_top))
            self.add_loss(self.zero_uy_h0_weight * term)
            self.zero_uy_h0.update_state(term)

        # 2) TV smoothness on right/bottom boundaries
        if self.tv_right_weight > 0.0:
            right_col = y_pred[:, :, W-1:W, :]            # (B,H,1,2)
            dH = right_col[:, 1:, :, :] - right_col[:, :-1, :, :]
            tv_r = tf.reduce_mean(tf.sqrt(eps + tf.square(dH)))
            self.add_loss(self.tv_right_weight * tv_r)
            self.tv_right.update_state(tv_r)

        if self.tv_bottom_weight > 0.0:
            bottom_row = y_pred[:, H-1:H, :, :]           # (B,1,W,2)
            dW = bottom_row[:, :, 1:, :] - bottom_row[:, :, :-1, :]
            tv_b = tf.reduce_mean(tf.sqrt(eps + tf.square(dW)))
            self.add_loss(self.tv_bottom_weight * tv_b)
            self.tv_bottom.update_state(tv_b)

        return tf.identity(y_pred)

    # Shape/dtype hints
    def compute_output_shape(self, input_shape):
        return input_shape

    def compute_output_signature(self, input_signature):
        return tf.TensorSpec(shape=input_signature.shape, dtype=input_signature.dtype)

    def get_config(self):
        return {
            **super().get_config(),
            "zero_ux_w0_weight": self.zero_ux_w0_weight,
            "zero_uy_h0_weight": self.zero_uy_h0_weight,
            "tv_right_weight": self.tv_right_weight,
            "tv_bottom_weight": self.tv_bottom_weight,
        }

# THIS ISN'T INSTANTIATED ANYWHERE
class NDStandardScaler(TransformerMixin):
    def __init__(self, **kwargs):
        self._scaler = StandardScaler(copy=True, **kwargs)
        self._orig_shape = None

    def fit(self, X, **kwargs):
        X = np.array(X)
        # Save the original shape to reshape the flattened X later
        # back to its original shape
        if len(X.shape) > 1:
            self._orig_shape = X.shape[1:]
        X = self._flatten(X)
        self._scaler.fit(X, **kwargs)
        return self

    def transform(self, X, **kwargs):
        X = np.array(X)
        X = self._flatten(X)
        X = self._scaler.transform(X, **kwargs)
        X = self._reshape(X)
        return X

    def _flatten(self, X):
        # Reshape X to <= 2 dimensions
        if len(X.shape) > 2:
            n_dims = np.prod(self._orig_shape)
            X = X.reshape(-1, n_dims)
        return X

    def _reshape(self, X):
        # Reshape X back to it's original shape
        if len(X.shape) >= 2:
            X = X.reshape(-1, *self._orig_shape)
        return X
    def inverse(self, X, **kwargs):
        X = np.array(X)
        X = self._flatten(X)
        X = self._scaler.inverse_transform(X, **kwargs)
        X = self._reshape(X)
        return X

@tf.keras.utils.register_keras_serializable()
class WeightedCombinedLoss(tf.keras.losses.Loss):
    def __init__(self, mse_weight=5*0.2, mape_weight=1e-4*0.2, mae_weight=1.0*0.6, name="weighted_combined_loss",reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE):
        super().__init__(name=name)
        self.mse = tf.keras.losses.MeanSquaredError()
        self.mape = tf.keras.losses.MeanAbsolutePercentageError()
        self.mae = tf.keras.losses.MeanAbsoluteError()
        self.mse_weight = mse_weight
        self.mape_weight = mape_weight
        self.mae_weight = mae_weight

    def call(self, y_true, y_pred):
        return (self.mae_weight * self.mae(y_true, y_pred) +
                self.mape_weight * self.mape(y_true, y_pred) +
                self.mse_weight * self.mse(y_true, y_pred))




class PhysModel:

    def __init__(self, custom_objects=None):
    
        print("Loading models and scalers...")
        
        # Set default custom objects if not provided
        if custom_objects is None:
            custom_objects = {
                "PositionalEmbedding": PositionalEmbedding,
                "ContinuousTokenProjection": ContinuousTokenProjection,
                "FeedForward": FeedForward,
                "EncoderBlock": EncoderBlock,
                "WeightedCombinedLoss": WeightedCombinedLoss,
                "DisplacementBoundaryConstraints": DisplacementBoundaryConstraints
            }
        
        # Load scalers
        self.scalerNDin = joblib.load('scalers/ScalerNDin.pckl')
        
        self.scalerNDintnorm = joblib.load('scalers/ScalerNDintnorm.pckl')
        
        # Load min-max normalization parameters
        self.Z_u_minmax = joblib.load('normalizers/Z_AEu64_minmax.pckl')
        self.Z_T_padded_minmax = joblib.load('normalizers/Z_AET64_padded_minmax')
        self.Z_cl_padded_minmax = joblib.load('normalizers/Z_AEcl64_padded_minmax')
        
        # Load displacement normalization parameters
        self.rawdatu1mpos = joblib.load("normalizers/rawdatu1mpos.pckl")
        self.rawdatu2mpos = joblib.load("normalizers/rawdatu2mpos.pckl")
        self.rawdatu1mneg = joblib.load("normalizers/rawdatu1mneg.pckl")
        self.rawdatu2mneg = joblib.load("normalizers/rawdatu2mneg.pckl")
        self.rawdatclinmax = joblib.load('normalizers/rawdatclinmax.pckl')
        
        # Load encoder models
        print("Loading displacement encoder...")
        self.transencmodel_u_Z64 = tf.keras.models.load_model(
            'encoders/transencmodeldisp_Z64(dm192h6l3).keras',
            custom_objects=custom_objects
        )
        
        print("Loading temperature/cooling encoder...")
        self.transencmodel_Z64_padded_multh = tf.keras.models.load_model(
            'encoders/transencmodel_Z64_padded(dm192h12l4)-H3.keras',
            custom_objects=custom_objects
        )
        
        # Load decoder models
        print("Loading displacement decoder...")
        self.dec64 = tf.keras.models.load_model(
            "decoders/AEu64(decoder)-H2.keras",
            custom_objects=custom_objects
        )
        
        print("Loading temperature decoder...")
        self.AET64_decoder_padded = tf.keras.models.load_model(
            "decoders/AET64(decoder)_padded-H3.keras"
        )
        
        print("Loading cooling decoder...")
        self.AEcl64_decoder_padded = tf.keras.models.load_model(
            "decoders/AEcl64_padded(decoder)-H3.keras"
        )
        
        print("All models loaded successfully!")
    
    def input_array(self,inputraw, inputtime):
  
        inputraw = inputraw.reshape(1,5)
        inputraw.shape
     
        self.inputtime = inputtime
        inputtimesq=inputtime**2
        inputtimesine=np.sin(inputtime)
        inputraw_lstm = np.empty([1,1221,8])

        for iind in range(1):
            inputraw_lstmtemp=np.repeat(inputraw[iind:iind+1,:],1221,axis=0)
            inputraw_lstm[iind]=np.concatenate((np.concatenate((np.concatenate((inputraw_lstmtemp,inputtime),axis=1),inputtimesq),axis=1),inputtimesine),axis=-1)
            if iind%50==0:
                print(iind)
                
        return inputraw_lstm
       
    def input_array_sets(self,inputraw, inputtime):
        
        inputraw = inputraw.T  # Transpose to get (3,5) shape
        print("new inputraw shape: ", inputraw.shape)
     
        inputtimesq = inputtime**2
        inputtimesine = np.sin(inputtime)
        inputraw_lstm = np.empty([3, 1221, 8])
        
        for iind in range(3):  # Changed from range(1) to range(3)
            inputraw_lstmtemp = np.repeat(inputraw[iind:iind+1, :], 1221, axis=0)
            inputraw_lstm[iind] = np.concatenate((np.concatenate((np.concatenate((inputraw_lstmtemp, inputtime), axis=1), inputtimesq), axis=1), inputtimesine), axis=-1)
            if iind % 50 == 0:
                print(iind)
        
        return inputraw_lstm
       
    # def input_array_sets(self,inputraw, inputtime):
  
        # inputraw = inputraw.reshape(-1,5)
        # inputraw.shape
     
        # inputtimesq=inputtime**2
        # inputtimesine=np.sin(inputtime)
        # inputraw_lstm = np.empty([inputraw.shape[0], 1221, 8])

        # for iind in range(inputraw.shape[0]):
            # inputraw_lstmtemp=np.repeat(inputraw[iind:iind+1,:],1221,axis=0)
            # inputraw_lstm[iind]=np.concatenate((np.concatenate((np.concatenate((inputraw_lstmtemp,inputtime),axis=1),inputtimesq),axis=1),inputtimesine),axis=-1)
            # if iind%50==0:
                # print(iind)
                
        # return inputraw_lstm
    
    def u_data(self, inputraw_lstm):

        # Scale input
        inputraw_lstmtest_sc = self.scalerNDin.transform(inputraw_lstm)
        
        # Predict latent space
        Ztest_transdisptil_mmsc = self.transencmodel_u_Z64.predict(inputraw_lstmtest_sc)
        
        # Denormalize latent space
        Ztest_transdisptil = (
            Ztest_transdisptil_mmsc * 
            (self.Z_u_minmax[1, :].reshape(1, 1, 64) - self.Z_u_minmax[0, :].reshape(1, 1, 64)) + 
            self.Z_u_minmax[0, :].reshape(1, 1, 64)
        )
        
        # Decode
        u1transtil_dec = np.empty([inputraw_lstm.shape[0], 1221, 30, 60])
        u2transtil_dec = np.empty([inputraw_lstm.shape[0], 1221, 30, 60])
        
        for decind in range(inputraw_lstm.shape[0]):
            utranstil_dectmp = self.dec64.predict(Ztest_transdisptil[decind], verbose=0)
            u1transtil_dec[decind] = np.where(
                utranstil_dectmp[:, :, :, 0] >= 0,
                utranstil_dectmp[:, :, :, 0] * self.rawdatu1mpos,
                utranstil_dectmp[:, :, :, 0] * self.rawdatu1mneg
            )
            u2transtil_dec[decind] = np.where(
                utranstil_dectmp[:, :, :, 1] >= 0,
                utranstil_dectmp[:, :, :, 1] * self.rawdatu2mpos,
                utranstil_dectmp[:, :, :, 1] * self.rawdatu2mneg
            )
            if decind % 4 == 0:
                print(decind)
        
        return u1transtil_dec, u2transtil_dec
    
    def enc_cl_T_prediction(self, inputraw_lstm):

        # Transform input with time normalization
        inputraw_lstm_tnorm = np.concatenate([
            inputraw_lstm[:, :, :6],
            (inputraw_lstm[:, :, 5:6] / 36000) ** 2,
            np.sin(inputraw_lstm[:, :, 5:6] / 36000)
        ], axis=2)
        
        # Scale input
        inputraw_lstmtest_sctnorm = self.scalerNDintnorm.transform(inputraw_lstm_tnorm)
        
        # Predict latent space
        Ztest_transcombmulthtil_padded_mmsc = self.transencmodel_Z64_padded_multh.predict(
            inputraw_lstmtest_sctnorm
        )
        
        return Ztest_transcombmulthtil_padded_mmsc
    
    def T_data(self, Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm):

        # Extract and denormalize temperature latent space
        Ztest_transmulthTtil_padded = (
            Ztest_transcombmulthtil_padded_mmsc[:, :, :64] * 
            (self.Z_T_padded_minmax[1, :].reshape(1, 1, 64) - 
             self.Z_T_padded_minmax[0, :].reshape(1, 1, 64)) + 
            self.Z_T_padded_minmax[0, :].reshape(1, 1, 64)
        )
        
        # Decode
        self.transmulthTtil_padded_dec = np.empty([inputraw_lstm.shape[0], 1221, 30, 60]) 
        
        print(inputraw_lstm)
        for tstind in range(inputraw_lstm.shape[0]):
            self.transmulthTtil_padded_dec[tstind] = (
                np.squeeze(
                    self.AET64_decoder_padded.predict(Ztest_transmulthTtil_padded[tstind]),
                    axis=-1
                )[:, 6:, 12:] * (inputraw_lstm[0, 0, 0] - 290) + 290
            )
        
        print("predicted results - temp", self.transmulthTtil_padded_dec)
        
        
        return self.transmulthTtil_padded_dec
    
    def cl_data(self, Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm):

        # Extract and denormalize cooling latent space
        Ztest_transmulthcltil_padded = (
            Ztest_transcombmulthtil_padded_mmsc[:, :, 64:] * 
            (self.Z_cl_padded_minmax[1, :].reshape(1, 1, 64) - 
             self.Z_cl_padded_minmax[0, :].reshape(1, 1, 64)) + 
            self.Z_cl_padded_minmax[0, :].reshape(1, 1, 64)
        )
        
        # Decode
        self.transmulthcltil_padded_dec = np.empty([inputraw_lstm.shape[0], 1221, 30, 60])
        
        for tstind in range(inputraw_lstm.shape[0]):
            self.transmulthcltil_padded_dec[tstind] = (
                np.squeeze(
                    self.AEcl64_decoder_padded.predict(Ztest_transmulthcltil_padded[tstind]),
                    axis=-1
                )[:, 6:, 12:] * self.rawdatclinmax
            )
        
        return self.transmulthcltil_padded_dec

    def get_aw(self): 
        self.Tdat_repack = self.transmulthTtil_padded_dec[:,:,14, 0] 
        self.cldat_repack = self.transmulthcltil_padded_dec[:,:,14, 0] 
        print("Tdat_repack: ", self.Tdat_repack)
        print("cldat_repack: ", self.cldat_repack)
        
        self.awdat_repack=1-np.exp(-3e-5*(self.Tdat_repack-228.75)*(self.cldat_repack*0.018/(0.12*1596)*100)**1.24)
        print("water activity: ", self.awdat_repack)
        
    def arrhenius_data(self, inputtime):
        k_0=3.31e48/60
        Ea=311.9e3
        beta=7.3
        awref=0.8
        self.inputtime = inputtime
        
        case =0
        self.k_arr=k_0*np.exp((Ea/8.314/self.Tdat_repack[case])*beta*(awref-self.awdat_repack[case]))
        # self.k_arr=k_0*np.exp((Ea/8.314/self.Tdat_repack[case]))
        print("k_arr: ", self.k_arr[980:1000], " /n at times: ", self.inputtime[980:1000], "/n temperature at thiese times: ", self.transedmulthTtil_padded_dec[980:1000])
        
        self.log_red_arr=1/np.log(10)*scipy.integrate.cumulative_trapezoid(self.k_arr,self.inputtime[:,0],axis=0,initial=0) # to be plotted the same way as mdpt temp
        
        print("log_red_arr: ", self.log_red_arr[980:1000])
        

def main():
    """Example usage of the PhysModel class."""
    
    # Initialize predictor once (loads all models)
    predictor = PhysModel()
    
    # Prepare input
    #T, RH, hT, h, w = 333, 10, 60, 1.5, 3
    
    T, RH, hT, h, w = [333,313,343], [10,1,5], [60,30,75], [1.5,1.5,1.5], [3,3,3]
   # T, RH, hT, h, w = [333,333,343], [10,10,10], [60,60,60], [1.5,1.5,1.5], [3,3,3]
    
    inputraw = np.array([T[0], RH[0], hT[0], h[0], w[0]])
    
    #inputrawsets = np.empty([5,3])
    inputrawsets = np.array([T, RH, hT, h, w])
    inputrawsets = inputrawsets.reshape(5,3)
    print("inputraw shape: ", inputrawsets)
    
    inputtime = np.array(
        list(range(0, 201)) + 
        list(range(205, 2005, 5)) + 
        list(range(2020, 10020, 20)) + 
        list(range(10100, 36100, 100))
    ).reshape(1221, -1)
    
    #inputraw_lstm = predictor.input_array(inputraw, inputtime)
    
    #inputraw_lstm = predictor.input_array_sets(inputraw, inputtime)
    inputraw_lstm = predictor.input_array_sets(inputrawsets, inputtime)
    print("inputraw_lstm shape: ", inputraw_lstm.shape)
    print("inputraw_lstm (first part): ", inputraw_lstm[:,0:20,:])
    
    # Now you can call predictions multiple times without reloading models
    
    # predictions
    u1_result, u2_result = predictor.u_data(inputraw_lstm)    
    print("u1 shape: ",u1_result.shape)
    
    Ztest_transcombmulthtil_padded_mmsc = predictor.enc_cl_T_prediction(inputraw_lstm)

    transmulthTtil_padded_dec = predictor.T_data(Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm)   
    print("predicted results of third param set", transmulthTtil_padded_dec[2])
    transmulthcltil_padded_dec = predictor.cl_data(Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm)    



    meshplotx,meshploty=np.empty([1,30,60]),np.empty([1,30,60])
    for mshind in range(1):
        linsptrialy=np.linspace(0,inputraw_lstm[(mshind),0,3]/100,30)
        linsptrialx=np.linspace(0,inputraw_lstm[(mshind),0,4]/200,60)
        meshplotx[mshind],meshploty[mshind]=np.meshgrid(linsptrialx,linsptrialy)

# Generates average field”

    transmulthTtil_padded_avg,transmulthMtil_padded_avg=np.empty([1,1221]),np.empty([1,1221])
 
    for csind in range(1):
        area=scipy.integrate.simpson(scipy.integrate.simpson(np.ones_like(meshplotx[csind]), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)
        for tind in range(1221):
 
            transmulthTtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transmulthTtil_padded_dec[csind,tind], meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
           
            transmulthMtil_padded_avg[csind,tind]=scipy.integrate.simpson(scipy.integrate.simpson(transmulthcltil_padded_dec[csind,tind]*0.018/(0.12*1596), meshploty[csind], axis=0), meshplotx[csind,0], axis=0)/area
           
        print(csind)

    # Generates contour plots “ 

    # figsp,axsp=plt.subplots(nrows=1,ncols=3,figsize=(16,2))
    # valspind=30
    # tstind=730
    # vmin,vmax=np.min(rawdatT_test[valspind][tstind]-273.15),np.max(rawdatT_test[valspind][tstind]-273.15)
    # norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    # levels = np.linspace(vmin, vmax, 21)
    # axsp[0].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,transedTtil_padded_dec[valspind][tstind]-273.15,cmap='plasma',levels=20)
    # axsp[1].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,transedmulthTtil_padded_dec[valspind][tstind]-273.15,cmap='plasma',levels=20)
    # cbT=axsp[2].contourf(meshplotx[valspind]*100,meshploty[valspind]*100,rawdatT_test[valspind][tstind]-273.15,cmap='plasma',levels=20)
    # cbar = figsp.colorbar(cbT, ax=axsp, location='right', shrink=0.9, pad=0.02)
    # figsp.savefig(r'Plots/TransedTspatwor.svg',dpi=300,format='svg',bbox_inches="tight", transparent=True)
    
    transmulthTtil_padded_avg = transmulthTtil_padded_avg.reshape(1221)
    transmulthMtil_padded_avg = transmulthMtil_padded_avg.reshape(1221)
    
    predictor.get_aw()
    predictor.arrhenius_data(inputtime)
    
    figavplt,axesav=plt.subplots(nrows=1,ncols=3,figsize=(12,5))
    avpltT=axesav[0].plot(inputtime,transmulthTtil_padded_avg,'b^',markersize=4)
    axesav[0].set_xlabel(r'Time(hr)')
    axesav[0].set_ylabel(r'Temperature $\left(^oC\right)$')
    axesav[0].set_title('Average temperature vs time')
    avpltcl=axesav[1].plot(inputtime, transmulthMtil_padded_avg,'bo',markersize=4)
    axesav[1].set_xlabel(r'Time(hr)')
    axesav[1].set_ylabel(r'Moisture content (db)')
    axesav[1].set_title('Moisture content(db) vs time')
    avpltcl=axesav[2].plot(inputtime, predictor.log_red_arr,'bo',markersize=4)
    axesav[2].set_xlabel(r'Time(hr)')
    axesav[2].set_ylabel(r'Arrhenius log cfu reduction (db)')
    axesav[2].set_title('Log cfu reduction vs time')
    
    plt.tight_layout()
    plt.show() 


                    
                    
    loss_fn = WeightedCombinedLoss(
        mse_weight=5*0.2,
        mape_weight=1e-4*0.2,
        mae_weight=1.0*0.6
    )


    




if __name__ == "__main__":
    main()