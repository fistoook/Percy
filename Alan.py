from model_data import EvaluationResult, TrainingProgress
from rich.console import Console
from rich.table import Table

GREEN = "\033[38;2;34;197;94m"
RED = "\033[38;2;239;68;68m"
RESET = "\033[0m"
class Alan:
    '''
        Alan is responsible for displaying models results in the terminal.
    '''
    def __init__(self):
        self.init_model_values = {}
        self.updating_model_values = {}

        self.console = Console()

    def register_model(self, model) -> None:
        name = model.get_name()
        weights = model.get_input_weights()
        bias = model.get_bias()

        self.init_model_values[name] = (weights.copy(), bias)
        self.updating_model_values[name] = (weights.copy(), bias)

    def update_terminal(self, progress: TrainingProgress) -> None:
        if progress.model_name not in self.init_model_values:
            raise ValueError(
                f"Model '{progress.model_name}' must be registered before training"
            )
    
        self.updating_model_values[progress.model_name] = (progress.weights, progress.bias)

        header = (
            f"{progress.model_name}\n"
            f"{'Parameter':<12}{'Initial':>12}"
            f"{'Current':>12}{'Change':>12}"
        )

        frame = (
            f"{header}\n"
            f"{self._build_weights(progress.model_name)}\n"
            f"{self._build_bias(progress.model_name)}\n"
        )

        print(f"\033[H\033[J{frame}", end="", flush=True)

    def display_results(self, *results: EvaluationResult) -> None:  
        if len(results) == 0:
            return

        evaluation_table = self._build_evaluation_table(results)
        self.console.print(evaluation_table)

    @staticmethod
    def _build_evaluation_table(results: tuple[EvaluationResult, ...]) -> Table:
        table = Table(title=f"Model Results")

        table.add_column("Name")
        table.add_column("Accuracy", justify="right")
        table.add_column("MSE", justify="right")

        for result in results:
            table.add_row(
                f"{result.model_name}",
                f"{result.accuracy:.2%}",
                f"{result.mse:.6f}"
            )

        return table

    @staticmethod
    def display_gate_results(inputs: list, labels: list, predictions: list, name: str) -> None:
        print(f" {name}")
        
        for input, label, prediction in zip(inputs, labels, predictions):
            color = RED
            
            if label == prediction:
                color = GREEN
            print(
                f"{input} {label} {color}{prediction}{RESET}\n"
            )

    def _build_weights(self, model_name: str) -> str:
        weights = self.updating_model_values[model_name][0]

        init_weights = self.init_model_values[model_name][0]

        rows = []
        for i, weight in enumerate(weights):
            rows.append(self._build_row(f"Weight {i}", init_weights[i], weight))
            
        return "\n".join(rows)

    def _build_bias(self, model_name: str) -> str:
        bias = self.updating_model_values[model_name][1]
        init_bias = self.init_model_values[model_name][1]

        return self._build_row("Bias", init_bias, bias)

    def _build_row(self, name: str, initial: float, current: float) -> str:
        difference = current - initial
        color = RESET

        if difference > 0:
            color = GREEN
        elif difference < 0:
            color = RED

        return (
            f"{name:<12}{initial:>12.4f}{current:>12.4f}"
            f"{color}{difference:>+12.4f}{RESET}"
        )