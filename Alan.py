from dataclasses import dataclass
from model_data import EvaluationResult, TrainingProgress
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich.live import Live
@dataclass
class ModelState:
    model_name: str
    progress: TrainingProgress | None = None
    result: EvaluationResult | None = None

    @property
    def status(self) -> Text:
        if self.result is not None:
            return Text("Finished", style="green")
        elif self.progress is not None:
            if self.progress.epoch == self.progress.total_epochs:
                return Text("Trained", style="yellow")
            return Text("Training", style="cyan")
        else:
            return Text("Waiting", style="dim")
class Alan:
    '''
        Alan is responsible for displaying models results in the terminal.
    '''
    def __init__(self):
        self.models: dict[str, ModelState] = {}
        self.console = Console()

    def register_model(self, model) -> None:
        self.models[model.name] = ModelState(model.name)

    def live_training(self) -> Live:
        return Live(
            get_renderable=self._build_dashboard,
            console=self.console,
            refresh_per_second=5
        )

    def update_training(self, progress: TrainingProgress) -> None:
        state = self.models[progress.model_name]

        state.progress = progress
        state.result = None

    def _build_dashboard(self) -> Table:
        table = Table(title="Training Dashboard")

        table.add_column("Model")
        table.add_column("Epoch", justify="right")
        table.add_column("Train MSE", justify="right")
        table.add_column("Test MSE", justify="right")
        table.add_column("Accuracy", justify="right")
        table.add_column("Status")

        for state in self.models.values():
            progress = state.progress
            result = state.result
            table.add_row(
                state.model_name,
                f"{progress.epoch}/{progress.total_epochs}" if progress else "—",
                f"{progress.average_loss:.6f}" if progress else "—",
                f"{result.mse:.6f}" if result else "—",
                f"{result.accuracy:.2%}" if result else "—",
                state.status
            )

        return table

    def update_results(self, *results: EvaluationResult) -> None:  
        if not results:
            return

        for result in results:
            self.models[result.model_name].result = result

    @staticmethod
    def _build_evaluation_table(results: tuple[EvaluationResult, ...]) -> Table:
        table = Table(title="Model Results")

        table.add_column("Name")
        table.add_column("Accuracy", justify="right")
        table.add_column("MSE", justify="right")

        best_accuracy = max(result.accuracy for result in results)
        best_mse = min(result.mse for result in results)

        worst_accuracy = min(result.accuracy for result in results)
        worst_mse = max(result.mse for result in results)

        for result in results:
            accuracy = Text(
                f"{result.accuracy:.2%}",
                style="bold green" if result.accuracy == best_accuracy else ""
            )

            mse = Text(
                f"{result.mse:.6f}",
                style="bold green" if result.mse == best_mse else ""
            )

            table.add_row(result.model_name, accuracy, mse)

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