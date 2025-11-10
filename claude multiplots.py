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
        self.scalerNDin = joblib.load('ScalerNDin.pckl')
        self.scalerNDintnorm = joblib.load('ScalerNDintnorm.pckl')
        
        # Load min-max normalization parameters
        self.Z_u_minmax = joblib.load('Z_AEu64_minmax.pckl')
        self.Z_T_padded_minmax = joblib.load('Z_AET64_padded_minmax')
        self.Z_cl_padded_minmax = joblib.load('Z_AEcl64_padded_minmax')
        
        # Load displacement normalization parameters
        self.rawdatu1mpos = joblib.load("rawdatu1mpos.pckl")
        self.rawdatu2mpos = joblib.load("rawdatu2mpos.pckl")
        self.rawdatu1mneg = joblib.load("rawdatu1mneg.pckl")
        self.rawdatu2mneg = joblib.load("rawdatu2mneg.pckl")
        self.rawdatclinmax = joblib.load('rawdatclinmax.pckl')
        
        # Load encoder models
        print("Loading displacement encoder...")
        self.transencmodel_u_Z64 = tf.keras.models.load_model(
            'transencmodeldisp_Z64(dm192h6l3).keras',
            custom_objects=custom_objects
        )
        
        print("Loading temperature/cooling encoder...")
        self.transencmodel_Z64_padded_multh = tf.keras.models.load_model(
            'transencmodel_Z64_padded(dm192h12l4)-H3.keras',
            custom_objects=custom_objects
        )
        
        # Load decoder models
        print("Loading displacement decoder...")
        self.dec64 = tf.keras.models.load_model(
            "AEu64(decoder)-H2.keras",
            custom_objects=custom_objects
        )
        
        print("Loading temperature decoder...")
        self.AET64_decoder_padded = tf.keras.models.load_model(
            "AET64(decoder)_padded-H3.keras"
        )
        
        print("Loading cooling decoder...")
        self.AEcl64_decoder_padded = tf.keras.models.load_model(
            "AEcl64_padded(decoder)-H3.keras"
        )
        
        print("All models loaded successfully!")
    
    def input_array(self, inputraw, inputtime):
        """
        Create input array for the model.
        Handles both single parameter set (1D) and multiple parameter sets (2D column format).
        
        Parameters:
        -----------
        inputraw : array, shape (5,) or (5, n_sets)
            For single set: [T, RH, hT, h, w]
            For multiple sets: each column is one parameter set
        inputtime : array, shape (1221, 1)
            Time points
            
        Returns:
        --------
        inputraw_lstm : array, shape (n_sets, 1221, 8)
        """
        # Determine if single or multiple parameter sets
        if inputraw.ndim == 1:
            n_sets = 1
            inputraw = inputraw.reshape(5, 1)
        else:
            n_sets = inputraw.shape[1]
        
        inputtimesq = inputtime**2
        inputtimesine = np.sin(inputtime)
        inputraw_lstm = np.empty([n_sets, 1221, 8])

        for iind in range(n_sets):
            inputraw_lstmtemp = np.repeat(inputraw[:, iind:iind+1].T, 1221, axis=0)
            inputraw_lstm[iind] = np.concatenate((np.concatenate((np.concatenate(
                (inputraw_lstmtemp, inputtime), axis=1), inputtimesq), axis=1), inputtimesine), axis=-1)
            if iind % 50 == 0:
                print(iind)
                
        return inputraw_lstm
    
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
        u1transtil_dec = np.empty([1, 1221, 30, 60])
        u2transtil_dec = np.empty([1, 1221, 30, 60])
        
        for decind in range(1):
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
        """
        Predict latent space for temperature and moisture.
        
        Parameters:
        -----------
        inputraw_lstm : array, shape (n_sets, 1221, 8)
            
        Returns:
        --------
        Ztest_transcombmulthtil_padded_mmsc : array, shape (n_sets, 1221, 128)
        """
        n_sets = inputraw_lstm.shape[0]
        
        # Transform input with time normalization
        inputraw_lstm_tnorm = np.concatenate([
            inputraw_lstm[:, :, :6],
            (inputraw_lstm[:, :, 5:6] / 36000) ** 2,
            np.sin(inputraw_lstm[:, :, 5:6] / 36000)
        ], axis=2)
        
        # Scale input - reshape to 2D, transform, reshape back
        original_shape = inputraw_lstm_tnorm.shape
        inputraw_lstm_tnorm_2d = inputraw_lstm_tnorm.reshape(-1, 8)
        inputraw_lstmtest_sctnorm_2d = self.scalerNDintnorm.transform(inputraw_lstm_tnorm_2d)
        inputraw_lstmtest_sctnorm = inputraw_lstmtest_sctnorm_2d.reshape(original_shape)
        
        # Predict latent space
        Ztest_transcombmulthtil_padded_mmsc = self.transencmodel_Z64_padded_multh.predict(
            inputraw_lstmtest_sctnorm
        )
        
        return Ztest_transcombmulthtil_padded_mmsc
    
    def T_data(self, Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm):
        """
        Decode temperature data from latent space.
        
        Parameters:
        -----------
        Ztest_transcombmulthtil_padded_mmsc : array, shape (n_sets, 1221, 128)
        inputraw_lstm : array, shape (n_sets, 1221, 8)
            
        Returns:
        --------
        transmulthTtil_padded_dec : array, shape (n_sets, 1221, 30, 60)
        """
        n_sets = inputraw_lstm.shape[0]
        
        # Extract and denormalize temperature latent space
        Ztest_transmulthTtil_padded = (
            Ztest_transcombmulthtil_padded_mmsc[:, :, :64] * 
            (self.Z_T_padded_minmax[1, :].reshape(1, 1, 64) - 
             self.Z_T_padded_minmax[0, :].reshape(1, 1, 64)) + 
            self.Z_T_padded_minmax[0, :].reshape(1, 1, 64)
        )
        
        # Decode
        transmulthTtil_padded_dec = np.empty([n_sets, 1221, 30, 60])
        
        print(inputraw_lstm)
        for tstind in range(n_sets):
            transmulthTtil_padded_dec[tstind] = (
                np.squeeze(
                    self.AET64_decoder_padded.predict(Ztest_transmulthTtil_padded[tstind]),
                    axis=-1
                )[:, 6:, 12:] * (inputraw_lstm[tstind, 0, 0] - 290) + 290
            )
        
        print("predicted results - temp", transmulthTtil_padded_dec)
        return transmulthTtil_padded_dec
    
    def cl_data(self, Ztest_transcombmulthtil_padded_mmsc, inputraw_lstm):
        """
        Decode moisture concentration data from latent space.
        
        Parameters:
        -----------
        Ztest_transcombmulthtil_padded_mmsc : array, shape (n_sets, 1221, 128)
        inputraw_lstm : array, shape (n_sets, 1221, 8)
            
        Returns:
        --------
        transmulthcltil_padded_dec : array, shape (n_sets, 1221, 30, 60)
        """
        n_sets = inputraw_lstm.shape[0]
        
        # Extract and denormalize cooling latent space
        Ztest_transmulthcltil_padded = (
            Ztest_transcombmulthtil_padded_mmsc[:, :, 64:] * 
            (self.Z_cl_padded_minmax[1, :].reshape(1, 1, 64) - 
             self.Z_cl_padded_minmax[0, :].reshape(1, 1, 64)) + 
            self.Z_cl_padded_minmax[0, :].reshape(1, 1, 64)
        )
        
        # Decode
        transmulthcltil_padded_dec = np.empty([n_sets, 1221, 30, 60])
        
        for tstind in range(n_sets):
            transmulthcltil_padded_dec[tstind] = (
                np.squeeze(
                    self.AEcl64_decoder_padded.predict(Ztest_transmulthcltil_padded[tstind]),
                    axis=-1
                )[:, 6:, 12:] * self.rawdatclinmax
            )
        
        return transmulthcltil_padded_dec


def main():
    """Example usage with three test cases."""
    
    # Initialize predictor once (loads all models)
    predictor = PhysModel()
    
    # Test 1: Three parameter sets
    print("=" * 60)
    print("Test 1: Three parameter sets")
    print("=" * 60)
    
    inputraw_multi = np.array([
        [333, 335, 330],    # T
        [10, 15, 12],       # RH
        [60, 65, 55],       # hT
        [1.5, 1.6, 1.4],    # h
        [3, 3.2, 2.8]       # w
    ])
    
    inputtime = np.array(
        list(range(0, 201)) + 
        list(range(205, 2005, 5)) + 
        list(range(2020, 10020, 20)) + 
        list(range(10100, 36100, 100))
    ).reshape(1221, -1)
    
    inputraw_lstm_multi = predictor.input_array(inputraw_multi, inputtime)
    print(f"Input array shape: {inputraw_lstm_multi.shape}")
    
    Ztest_multi = predictor.enc_cl_T_prediction(inputraw_lstm_multi)
    print(f"Latent space shape: {Ztest_multi.shape}")
    
    transmulthTtil_padded_dec_multi = predictor.T_data(Ztest_multi, inputraw_lstm_multi)
    transmulthcltil_padded_dec_multi = predictor.cl_data(Ztest_multi, inputraw_lstm_multi)
    
    print(f"Temperature data shape: {transmulthTtil_padded_dec_multi.shape}")
    print(f"Moisture data shape: {transmulthcltil_padded_dec_multi.shape}")
    
    # Test 2: Single parameter set (backward compatibility)
    print("\n" + "=" * 60)
    print("Test 2: Single parameter set")
    print("=" * 60)
    
    inputraw_single = np.array([333, 10, 60, 1.5, 3])
    
    inputraw_lstm_single = predictor.input_array(inputraw_single, inputtime)
    print(f"Input array shape: {inputraw_lstm_single.shape}")
    
    Ztest_single = predictor.enc_cl_T_prediction(inputraw_lstm_single)
    
    transmulthTtil_padded_dec_single = predictor.T_data(Ztest_single, inputraw_lstm_single)
    transmulthcltil_padded_dec_single = predictor.cl_data(Ztest_single, inputraw_lstm_single)
    
    print(f"Temperature data shape: {transmulthTtil_padded_dec_single.shape}")
    print(f"Moisture data shape: {transmulthcltil_padded_dec_single.shape}")
    
    # Test 3: Five parameter sets
    print("\n" + "=" * 60)
    print("Test 3: Five parameter sets")
    print("=" * 60)
    
    inputraw_five = np.array([
        [333, 335, 330, 328, 340],    # T
        [10, 15, 12, 8, 20],           # RH
        [60, 65, 55, 58, 70],          # hT
        [1.5, 1.6, 1.4, 1.45, 1.7],    # h
        [3, 3.2, 2.8, 2.9, 3.5]        # w
    ])
    
    inputraw_lstm_five = predictor.input_array(inputraw_five, inputtime)
    print(f"Input array shape: {inputraw_lstm_five.shape}")
    
    Ztest_five = predictor.enc_cl_T_prediction(inputraw_lstm_five)
    
    transmulthTtil_padded_dec_five = predictor.T_data(Ztest_five, inputraw_lstm_five)
    transmulthcltil_padded_dec_five = predictor.cl_data(Ztest_five, inputraw_lstm_five)
    
    print(f"Temperature data shape: {transmulthTtil_padded_dec_five.shape}")
    print(f"Moisture data shape: {transmulthcltil_padded_dec_five.shape}")


if __name__ == "__main__":
    main()