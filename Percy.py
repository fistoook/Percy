import numpy as np
class Percy:
    '''
        Percy is a percepteron made from scratch.
    '''
    def __init__(self, number_entrances: int, epochs: int = 1000, learning_rate: float = 0.01, activation: str = "step") -> None:
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.number_entrances = number_entrances
        self.weights = np.zeros(number_entrances)
        self.epochs = epochs
        self.name = "Percy"
        self._init_activation(activation)

    def get_bias(self) -> float:
        return self.bias

    def get_input_weights(self) -> np.array:
        return self.weights

    def get_name(self) -> str:
        return self.name

    def _init_activation(self, activation):
        match activation.lower():
            case "step": self.activation = self._step
            case "sigmoid": self.activation = self._sigmoid
            case _: raise ValueError(f"Unsupported activation function {activation}.")

    @staticmethod
    def _step(weighted_sum: float) -> int:
        if weighted_sum > 0: return 1
        return 0

    @staticmethod
    def _sigmoid(weighted_sum: float) -> float:
        return (1 / (1 + np.exp(-weighted_sum)))

    def _forward(self, sample) -> float:
        weighted_sum = np.dot(self.weights, sample) + self.bias # wx + b

        return self.activation(weighted_sum) # (σ(wx+b)

    @staticmethod
    def _loss(prediction: float, label: int) -> float:
        return (prediction - label) ** 2 # (σ(wx+b) - y) ** 2

    @staticmethod
    def _sigmoid_gradient(sample: np.ndarray, prediction: float, label: int) -> tuple[np.ndarray, float]:
        '''
            Our goal is to derive the parital derivatives
            of the loss function, L = (σ(wx+b) - y) ** 2 in respect
            to the every weight and the biases. 
            we will apply the chain rule in the following manner:
                - e = wx+b
                - p = σ(e) = σ(wx+b)
                - v = p - y = σ(e) - y = σ(wx+b) - y
                - u = v ** 2 = (σ(wx+b) - y) ** 2
            then calculate the partial direvatives, for example:
            
            ∂L/∂w = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂w

            the vector [∂L/∂w1, ∂L/∂w2, ∂L/∂w3,..., ∂L/∂wn, ∂L/∂b] is the gradient.

            partial direvative in respect to weights:

            ∂L/∂w = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂w =
                = 2(σ(wx+b) - y)σ(wx+b)(1 - σ(wx+b))x

            partial direvative in respect to b:

            ∂L/∂b = ∂u/∂v * ∂v/∂p * ∂p/∂e * ∂e/∂b =
                    = 2(σ(wx+b) - y)σ(wx+b)(1 - σ(wx+b))
        '''
        dz = 2 * (prediction - label) * prediction * (1 - prediction)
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

                if self.activation == self._step:
                    self.weights += (label - prediction) * sample * self.learning_rate
                    self.bias += (label - prediction) * self.learning_rate

                elif self.activation == self._sigmoid:
                    loss = self._loss(prediction, label)
                    total_loss += loss

                    dw, db = self._sigmoid_gradient(sample, prediction, label)

                    self.weights -= dw * self.learning_rate
                    self.bias -= db * self.learning_rate

            if self.activation == self._sigmoid:
                average_loss = total_loss / len(inputs)
                self.loss_history.append(average_loss)

            if j % 10 == 0 or j == self.epochs - 1:
                if on_epoch_end is not None:
                    on_epoch_end(self.name, self.weights.copy(), self.bias)

    def predict_one(self, sample) -> int:
        return int(self._forward(sample) >= 0.5)

    def test(self, inputs: list, labels: list) -> tuple[float, float]:
        correct = 0
        total_loss = 0

        for sample, label in zip(inputs, labels, strict=True):
            prediction = self._forward(sample)
            classification = int(prediction >= 0.5)

            total_loss += self._loss(prediction, label)
            correct += (classification == label)

        accuracy = correct / len(inputs)
        mse = total_loss / len(inputs)

        return accuracy, mse

    def reset(self) -> None:
        self.bias = 0.0
        self.weights = np.zeros(self.number_entrances)