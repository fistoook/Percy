import matplotlib.pyplot as plt
import numpy as np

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


def plot_network(model, feature_names=None, ax=None, max_weight=None) -> None:
    """Draw a built, fully connected Keras network using its current weights."""
    weights = [layer.kernel.numpy() for layer in model.layers if hasattr(layer, "kernel")]
    if not weights or any(w.ndim != 2 for w in weights):
        raise ValueError("Build the model first and use fully connected layers.")

    sizes = [weights[0].shape[0]] + [w.shape[1] for w in weights]
    if feature_names is not None and len(feature_names) != sizes[0]:
        raise ValueError("Provide one feature name per input.")

    # Center each layer vertically, even when the layers have different widths.
    positions = [np.arange(n)[::-1] - (n - 1) / 2 for n in sizes]
    width = max(8, 3 * len(sizes))
    height = max(4, 0.4 * max(sizes) + 1.5)
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.axis("off")

    # Use the same scale for every layer so line widths are comparable.
    if max_weight is None:
        max_weight = max(np.abs(w).max() for w in weights) or 1
    for x, matrix in enumerate(weights):
        for (i, j), weight in np.ndenumerate(matrix):
            strength = abs(weight) / max_weight
            color = "tab:blue" if weight > 0 else "tab:red"
            ax.plot([x, x + 1], [positions[x][i], positions[x + 1][j]],
                    color=color, linewidth=0.3 + 2.5 * strength, alpha=0.8 * strength)

    top = max(sizes) / 2 + 0.4
    for x, ys in enumerate(positions):
        label, color = f"Hidden {x}", "#5550b5"
        if x == 0:
            label, color = "Input", "#197f7a"
        elif x == len(sizes) - 1:
            label, color = "Output", "#c76020"

        ax.scatter([x] * len(ys), ys, s=160 if standalone else 65, color=color, edgecolors="white", zorder=3)
        heading = f"{label} ({len(ys)})" if standalone else str(len(ys))
        ax.text(x, top, heading, ha="center", color=color, weight="bold")

    if feature_names is not None:
        for y, name in zip(positions[0], feature_names):
            ax.annotate(name, (0, y), xytext=(-12, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=9)

    ax.set_ylim(-top, top + 0.5)
    ax.plot([], [], color="tab:blue", label="Positive weight")
    ax.plot([], [], color="tab:red", label="Negative weight")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False)
    if standalone:
        plt.show()


def plot_experiments(results, names, feature_names):
    runs = [results[name] for name in names]
    max_weight = max(abs(layer.kernel.numpy()).max()
                     for run in runs for layer in run.model.layers) or 1

    fig, axes = plt.subplots(3, len(runs), figsize=(5 * len(runs), 9),
                             height_ratios=[2.6, 1, 1], layout="constrained",
                             sharey="row", squeeze=False)
    last_epoch = max(len(run.history["loss"]) for run in runs)
    for column, (name, run) in enumerate(zip(names, runs)):
        network, loss, accuracy = axes[:, column]
        plot_network(run.model, feature_names if column == 0 else None,
                     ax=network, max_weight=max_weight)
        network.set_title(f"{name}  |  Test {run.test_accuracy:.1%}", weight="bold")

        epochs = range(1, len(run.history["loss"]) + 1)
        loss.plot(epochs, run.history["loss"], color="#6151b7")
        loss.set_title("Training MSE" if run.model.loss == "mse" else "Training cross-entropy")
        accuracy.plot(epochs, np.array(run.history["accuracy"]) * 100, color="#13776d")
        accuracy.set(title="Training accuracy (%)", xlabel="Epoch")
        for ax in (loss, accuracy):
            ax.set_xlim(1, last_epoch)
            ax.grid(alpha=0.2)

    plt.show()
