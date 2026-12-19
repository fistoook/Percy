import matplotlib.pyplot as plt

def plot_loss(loss_history):
    epochs = range(1, len(loss_history) + 1)

    plt.plot(epochs, loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("Training Loss")
    plt.grid(alpha=0.3)
    plt.show()

def plot_loss_comparison(histories: dict[str, list[float]], first: int = 20) -> None:

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4), layout="constrained"
    )

    for ax, limit, title in zip(
        axes,
        (first, None),
        (f"First {first} epochs", "All epochs")
    ):
        for i, (name, history) in enumerate(histories.items()):
            losses = history[:limit]
            epochs = range(1, len(losses) + 1)

            style = "--" if i % 2 == 1 else "-"

            ax.plot(epochs, losses, style, label=name)

        ax.set(
            title=title,
            xlabel="Epoch",
            ylabel="Training MSE"
        )

        ax.grid(alpha=0.25)

    axes[1].legend()
    plt.show()