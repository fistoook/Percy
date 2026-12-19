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
    '''Monitors training progress and displays model evaluations'''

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

        results = [
            state.result
            for state in self.models.values()
        ]

        all_finished = len(results) >= 2 and all(results)

        if all_finished:
            best_accuracy = max(result.accuracy for result in results)
            worst_accuracy = min(result.accuracy for result in results)

            best_mse = min(result.mse for result in results)
            worst_mse = max(result.mse for result in results)

        for state in self.models.values():
            progress = state.progress
            result = state.result

            accuracy = Text(f"{result.accuracy:.2%}" if result else "—")
            mse = Text(f"{result.mse:.6f}" if result else "—")

            if all_finished:
                if best_accuracy != worst_accuracy:
                    if result.accuracy == best_accuracy:
                        accuracy.stylize("bold green")
                    elif result.accuracy == worst_accuracy:
                        accuracy.stylize("bold red")

                if best_mse != worst_mse:
                    if result.mse == best_mse:
                        mse.stylize("bold green")
                    elif result.mse == worst_mse:
                        mse.stylize("bold red")

            table.add_row(
                state.model_name,
                f"{progress.epoch}/{progress.total_epochs}" if progress else "—",
                f"{progress.average_loss:.6f}" if progress else "—",
                mse,
                accuracy,
                state.status
            )

        return table

    def update_results(self, *results: EvaluationResult) -> None:  
        for result in results:
            self.models[result.model_name].result = result

    def display_gate_results(self, inputs: list, results: dict) -> None:
        table = Table(title="Logic Gates")

        table.add_column("Gate")

        for a, b in inputs:
            table.add_column(f"({a}, {b})", justify="center")

        table.add_column("Accuracy", justify="right")

        for gate, (labels, predictions, result) in results.items():
            cells = []

            for prediction, label in zip(predictions, labels, strict=True):
                if prediction == label:
                    cells.append(Text(str(prediction), style="green"))
                else:
                    cells.append(Text(f"{prediction}", style="bold red"))

            table.add_row(
                gate.upper(),
                *cells,
                f"{result.accuracy:.0%}",
            )

        self.console.print(table)