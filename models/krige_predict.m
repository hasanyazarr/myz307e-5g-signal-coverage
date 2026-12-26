function yhat = krige_predict(model, Xlte, xy)
%KRIGE_PREDICT Predict 5G (dBm) with a model trained by krige_fit_predict.
%
%   model  fourth output of krige_fit_predict
%   Xlte   the five 4G inputs, one row per square (see lte_features)
%   xy     position in metres, on the same grid as in training

yhat = predict(model.forest, Xlte) + predict(model.gp, xy);
end
