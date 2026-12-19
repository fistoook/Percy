from rich.live import Live
from rich.table import Table
from time import sleep


def build_table(epoch):
    table = Table(title="Training Progress")

    table.add_column("Model")
    table.add_column("Epoch")
    table.add_column("Status")

    table.add_row(
        "Percy",
        f"{epoch}/100",
        "[cyan]Training[/cyan]"
    )

    return table


with Live(build_table(0), refresh_per_second=10) as live:
    for epoch in range(1, 101):
        live.update(build_table(epoch))
        sleep(0.1)