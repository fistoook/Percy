import numpy as np
from model_data import EvaluationResult, TrainingProgress
class Percy:
    '''
        Percy is a percepteron made from scratch.
    '''
    def __init__(self, 
                 number_entrances: int, 
                 epochs: int = 1000, 
                 learning_rate: float = 0.01, 
                 activation: str = "step",
                 initialization: str = "zeros") -> None:
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.number_entrances = number_entrances
        self.epochs = epochs
        self.name = f"Percy-{activation}"
        self._init_weights(initialization, number_entrances)
        self._init_activation(activation)

    def get_bias(self) -> float:
        return self.bias

    def get_input_weights(self) -> np.array:
        return self.weights

    def get_name(self) -> str:
        return self.name

    def _init_weights(self, initialization: str, number_entrances: int) -> None:
        match initialization.lower():
            case "zeros":
                self.weights = np.zeros(number_entrances)
            case "random":
                rng = np.random.default_rng(42)

                self.weights = rng.normal(
                    loc=0,
                    scale=0.01,
                    size=number_entrances
                )
            case _:
                raise ValueError(f"Unsupported weight initialization {initialization}.")

    def _init_activation(self, activation) -> None:
        match activation.lower():
            case "step": 
                self.activation = lambda x: int(x >= 0)
                self.derivative = None
            case "sigmoid": 
                self.activation = lambda x: 1 / (1 + np.exp(-x))
                self.derivative = lambda p: p * (1 - p)
            case "tanh": 
                self.activation = lambda x: np.tanh(x)
                self.derivative = lambda p: 1 - p**2
            case "relu": 
                self.activation = lambda x: np.maximum(0, x)
                self.derivative = lambda p: 1 if p > 0 else 0
            case "lrelu": 
                self.activation = lambda x: np.maximum(0.01 * x, x)
                self.derivative = lambda p: 1.0 if p > 0 else 0.01
            case _: 
                raise ValueError(f"Unsupported activation function {activation}.")

    def _forward(self, sample) -> float:
        weighted_sum = np.dot(self.weights, sample) + self.bias # wx + b

        return self.activation(weighted_sum) # A(wx+b)

    @staticmethod
    def _loss(prediction: float, label: int) -> float:
        return (prediction - label) ** 2 # (σ(wx+b) - y) ** 2

    def _gradient(self, sample: np.ndarray, prediction: float, label: int) -> tuple[np.ndarray, float]:
        '''
            Our goal is to derive the parital derivatives
            of the loss function, L = (A(wx+b) - y) ** 2 in respect
            to the every weight and the biases. 
            A is an activation function.
            we will apply the chain rule in the following manner:
                - e = wx+b
                - p = A(e) = A(wx+b)
                - v = p - y = A(e) - y = A(wx+b) - y
                - u = v ** 2 = (A(wx+b) - y) ** 2
            then calculate the partial direvatives, for example:
            
            ∂L/∂w = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂w
            ∂L/∂b = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂b

            the vector [∂L/∂w1, ∂L/∂w2, ∂L/∂w3,..., ∂L/∂wn, ∂L/∂b] is the gradient.

            partial direvative in respect to weights:

            ∂L/∂w = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂w =
                = 2(A(wx+b) - y)A'(wx + b)x

            partial direvative in respect to b:

            ∂L/∂b = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂b =
                    = 2(A(wx+b) - y)A'(wx + b)
        '''
        dz = 2 * (prediction - label) * self.derivative(prediction)
        dw = dz * sample
        db = dz

        return dw, db
        
    def fit(self, inputs: list, labels: list, on_epoch_end=None) -> None:
        inputs = np.asarray(inputs, dtype=float)

        self.loss_history = []

        for j in range(self.epochs):
            total_loss = 0.0

            for sample, label in zip(inputs, labels):
                prediction = self._forward(sample)

                loss = self._loss(prediction, label)
                total_loss += loss

                if self.derivative is None:
                    # Step activation, classic learning rule
                    self.weights += (label - prediction) * sample * self.learning_rate
                    self.bias += (label - prediction) * self.learning_rate
                
                else:
                    # Gradient descend
                    dw, db = self._gradient(sample, prediction, label)

                    self.weights -= dw * self.learning_rate
                    self.bias -= db * self.learning_rate

            average_loss = total_loss / len(inputs)
            self.loss_history.append(average_loss)

            if (j + 1) % 10 == 0 or j == self.epochs - 1:
                if on_epoch_end is not None:
                    progress = TrainingProgress(
                        model_name=self.name,
                        epoch=j+1,
                        total_epochs=self.epochs,
                        weights=self.weights.copy(),
                        bias=self.bias,
                        average_loss=average_loss
                    )

                    on_epoch_end(progress)

    def predict_one(self, sample) -> int:
        return int(self._forward(sample) >= 0.5)

    def test(self, inputs: list, labels: list) -> EvaluationResult:
        correct = 0
        total_loss = 0

        for sample, label in zip(inputs, labels, strict=True):
            prediction = self._forward(sample)
            classification = int(prediction >= 0.5)

            total_loss += self._loss(prediction, label)
            correct += (classification == label)

        return EvaluationResult(
            model_name=self.name,
            total_samples=len(inputs),
            correct_predictions=correct,
            total_loss=total_loss
        )

    def reset(self) -> None:
        self.bias = 0.0
        self.weights = np.zeros(self.number_entrances)