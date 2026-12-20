# Who Percy?

I built Percy to understand what happens inside `fit()`. He’s a single neuron written in Python and NumPy, with two ways to learn from a labeled example.

A classic **perceptron** updates its weights when it gets the class wrong. The **sigmoid** version can update its weights even when it gets the class right (hopefully for the better).

That’s the key. If the correct label is 1, both 0.51 and 0.99 count as correct predictions. But the first leaves a lot more room to improve.

Honestly, the hardest part for me was translating the math of gradient descent into code. In the end, it came down to a few lines of Python and a few hours of *“What the actual…?”*

## What Percy?

**Banknotes.** Can Percy tell genuine banknotes from forgeries using just variance, skewness, kurtosis and entropy? I trained both versions on the same split of the [UCI Banknote Authentication dataset](https://archive.ics.uci.edu/dataset/267/banknote+authentication).

| Learning rule | Correct on the test set | Accuracy |
| --- | ---: | ---: |
| Perceptron | 266 / 275 | 96.73% |
| Sigmoid with squared error | 271 / 275 | 98.55% |

These results come from one stratified 80/20 split (seed 67). [Banky](Banky.py) fits the scaler on the 1,097 training examples and applies it to both sets. Both models start at zero and train for 1,000 epochs with a learning rate of 0.01. 

**Landscapes.** [Pixie](Pixie.py) reduces each photo to three numbers, the average red, green and blue intensities. Percy uses those three values to classify the scene.

So Percy can learn pretty much anything you feed him. *Or can he?*

## How Percy?

For each example, [Percy](Percy.py) multiplies each input by its weight, adds up the results and adds a bias. The sigmoid function turns that sum into a prediction between 0 and 1.

To see how a prediction changes the weights, here are those few lines from `_sigmoid_gradient()`.

```python
dz = 2 * (prediction - label) * prediction * (1 - prediction)
dw = dz * sample
db = dz
```

`dz` measures how sensitive the squared error is to the weighted sum. From that one number, Percy gets a gradient for every weight (`dw`) and for the bias (`db`). After each example, he takes a small step in the opposite direction of the gradient.

I worked through the same idea in a [gradient descent notebook](concepts/gradient_descend.ipynb) using a function whose minimum you can find by hand.

## Try Percy

The [banknote CSV](datasets/banknote_data.csv) and [photos](assets/) are included. To reproduce the banknote comparison, install these packages in a Python 3.12 environment.

```sh
python -m pip install numpy pandas scikit-learn
```

Run this in a Python shell or notebook from the repository root.

```python
from Banky import Banky
from Percy import Percy

data = Banky()
for activation in ("step", "sigmoid"):
    model = Percy(4, activation=activation)
    model.fit(*data.get_training_data())
    print(activation, model.test(*data.get_testing_data()))
```

Please use the code with caution and review it before running.

## What’s next?

- [ ] Give Percy and [TensorPercy](TensorPercy.py) a shared evaluation result that names the loss each model uses.
- [ ] Show feature names, epoch progress and training loss in [Alan](Alan.py) with Rich.
- [ ] Check the gradients against numerical estimates in an automated test.
- [ ] Build a hidden layer from scratch and try handwritten digit classification.

---

Yeah machine learns this machine learns that
use code with caution