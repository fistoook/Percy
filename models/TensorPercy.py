import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np

class TensorPercy(tf.keras.Sequential):
    '''
        TensorPercy is a single nueron model, that uses the tensorflow Sequntial class with some addons. 
    '''
    def __init__(self, number_entrances, epohcs=100, learning_rate=0.01, activation="sigmoid", optimizer_name="SGD"):

        super().__init__([tf.keras.layers.Dense(
            1, activation=activation, input_shape=(number_entrances,))]
        )
        optimizer = tf.keras.optimizers.get(optimizer_name)
        optimizer.learning_rate = learning_rate

        self.epochs = epohcs

        self.compile(
            optimizer=optimizer, 
            loss='binary_crossentropy', 
            metrics =['accuracy']
        )

        self.name = f"TensorPercy-{activation}-{optimizer_name}"

    def get_bias(self) -> float:
        return float(self.layers[0].bias.numpy()[0])

    def get_input_weights(self) -> np.array:
        return self.layers[0].kernel.numpy().flatten()

    def get_name(self) -> str:
        return self.name

    def fit(self, inputs: list, labels: list, on_epoch_end=None) -> None:
        inputs = np.asarray(inputs, dtype=float)
        labels = np.asarray(labels, dtype=float)

        
        def _epohc_handler(epohc, logs):
            weights, bias = self.layers[0].get_weights()

            if on_epoch_end is not None:
                on_epoch_end(self.name, weights.flatten(), bias[0])

        super().fit(
            inputs,
            labels,
            epochs=self.epochs, 
            verbose=0,
            callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=_epohc_handler)]
        )
            
    def predict_one(self, input) -> int:
        prediction = self.predict(np.array([input]), verbose=0)
        return int((prediction >= 0.5).item(0))

    def test(self, inputs: list, labels: list, on_test_end=None) -> None:
        loss, accuracy = self.evaluate(
            np.asarray(inputs, dtype=float),
            np.asarray(labels, dtype=float), 
            verbose=0
        )

        if on_test_end is not None:
            on_test_end(self.name, loss, accuracy)