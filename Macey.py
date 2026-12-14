import random
from Percy import Percy
from TensorPercy import TensorPercy
from Plotter import plot_loss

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

    def banknote_classification(self):
        percy = Percy(4, activation="sigmoid")

        for z in range(-5, 6):
            print(f"{z:3} -> {percy.activation(z):.4f}")

        self.alan.register_model(percy)

        X_train, y_train = self.banky.get_training_data()
        
        percy.fit(X_train, y_train, on_epoch_end=self.alan.update_terminal)

        plot_loss(percy.loss_history)
    
        X_test, y_test = self.banky.get_testing_data()
    
        results = percy.test(X_test, y_test)

        self.alan.display_results(percy.get_name(), results)

    def _init_models(self) -> list:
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