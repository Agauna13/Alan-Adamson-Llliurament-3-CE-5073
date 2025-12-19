import pickle
import numpy as np

from flask import Flask, jsonify, request

from python_penguin_predictor_service import predict_single

app = Flask("penguins-predict-svm")

with open("models/model_penguins_svm.pck", "rb") as f:
    dv, sc, model = pickle.load(f)

species_map = {
    0: "Adelie",
    1: "Chinstrap",
    2: "Gentoo"
}

@app.route("/predict", methods=["POST"])
def predict():
    penguin = request.get_json()
    species, prediction = predict_single(penguin, dv, sc, model)

    result = {
        "predicted_species": species_map[species],
        "predicted_class": species,
        "probabilities": [float(p) for p in prediction],
        "max_probability": float(np.max(prediction)),
    }

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=8001)