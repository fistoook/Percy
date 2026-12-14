import matplotlib.pyplot as plt

def plot_loss(loss_history):
    epochs = range(1, len(loss_history) + 1)

    plt.plot(epochs, loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("Training Loss")
    plt.grid(alpha=0.3)
    plt.show()