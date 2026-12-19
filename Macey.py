import random
from Percy import Percy
from Plotter import plot_loss_comparison

class Macey:
    '''
        Macey is reponsible for connecting the data preparation, models, and gui.
    '''
    def __init__(self, goeis, pixie, alan, banky):
        self.goeis = goeis
        self.pixie = pixie
        self.alan = alan
        self.banky = banky

    def image_classification(self):
        self._init_models()

        self.pixie.fit(self.models, self.alan.update_terminal)
        self.pixie.test(self.models, self.alan.display_results)

        self.refresh()
        self._init_goeis()

    def banknote_classification(self) -> None:
        activations = ("step", "sigmoid", "tanh", "relu", "lrelu")

        models = [
            Percy(4, activation=name, initialization="random")
            for name in activations
        ]

        for model in models:
            self.alan.register_model(model)

        X_train, y_train = self.banky.get_training_data()
        X_test, y_test = self.banky.get_testing_data()
        
        with self.alan.live_training():
            for model in models:
                model.fit(X_train, y_train, on_epoch_end=self.alan.update_training)

                result = model.test(X_test, y_test)

                self.alan.update_results(result)

        histories = {
            model.name: model.loss_history
            for model in models
        }

        plot_loss_comparison(histories)

    def logical_gates_classification(self):
        '''
            Lets see if we can get our models to classify our logical gates.
        '''

        print("#### Gate Classification ####")

        def check_gate(gate_inputs: list, gate_labels: list, trained_model, gate_name: str) -> None:
            predictions = [trained_model.predict_one(input) for input in gate_inputs]

            print(f" {gate_name}")
            for input, prediction in zip(gate_inputs, predictions):
                print(
                    f"{input} {prediction}"
                )

        # prepare Percy
        percy = Percy(number_entrances=2, activation="step")
        self.alan.register_model(percy)

        # and gate
        and_inputs = [[0,0], [0,1], [1,0], [1,1]]
        and_labels = [0, 0, 0, 1]

        percy.fit(inputs=and_inputs, labels=and_labels, on_epoch_end=None)

        results = percy.test(inputs=and_inputs, labels=and_labels)

        self.alan.display_results(results)

        check_gate(and_inputs, and_labels, percy, "and")


        percy.reset()


        # or gate
        or_inputs = [[0,0], [0,1], [1,0], [1,1]]
        or_labels = [0, 1, 1, 1]

        percy.fit(inputs=or_inputs, labels=or_labels, on_epoch_end=None)

        results = percy.test(inputs=or_inputs, labels=or_labels)

        self.alan.display_results(results)

        check_gate(or_inputs, or_labels, percy, "or")


        percy.reset()

        # xor gate
        xor_inputs = [[0,0], [0,1], [1,0], [1,1]]
        xor_labels = [0, 1, 1, 0]

        percy.fit(inputs=xor_inputs, labels=xor_labels, on_epoch_end=None)

        results = percy.test(inputs=xor_inputs, labels=xor_labels)

        self.alan.display_results(results)

        check_gate(xor_inputs, xor_labels, percy, "xor")


        percy.reset()


    def _init_models(self) -> list:
        from TensorPercy import TensorPercy

        self.percy = Percy(3)  
        self.tensor_percy_sigmoid_sgd = TensorPercy(3, activation="sigmoid", optimizer_name="SGD")
        self.tensor_percy_sigmoid_adam = TensorPercy(3, activation="sigmoid", optimizer_name="adam")

        self.models = [
            self.percy, 
            self.tensor_percy_sigmoid_sgd,  
            self.tensor_percy_sigmoid_adam, 
        ]

        for model in self.models:
            self.alan.register_model(model)

    def _init_goeis(self):
        for goey in self.goeis:
            goey.start(self.refresh)

    def refresh(self):
        pick1, pick2 = self._pick_images()
        predictions = {}

        images = (
            self.pixie.assets[pick1], 
            self.pixie.assets[pick2]
            )
        
        classifications = (
            self.pixie.classifiers[self.pixie.labels[pick1]], 
            self.pixie.classifiers[self.pixie.labels[pick2]]
            )
        
        input1, input2 = (
            self.pixie.inputs[pick1], 
            self.pixie.inputs[pick2]
            )

        for model in self.models:
            prediction1 = self.pixie.classifiers[model.predict_one(input1)]
            prediction2 = self.pixie.classifiers[model.predict_one(input2)]
        
            predictions[model.name] = (prediction1, prediction2)


        for goey in self.goeis:
            goey.update_widgets(images, predictions, classifications)

    def _pick_images(self):
        return (random.randrange(len(self.pixie.assets)), random.randrange(len(self.pixie.assets)))