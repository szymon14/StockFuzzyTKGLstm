import matplotlib.pyplot as plt

def paintPlot(actual, predictions, stockSign):
    if hasattr(actual, 'cpu'):
        actual = actual.cpu().numpy()
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().numpy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # plot 1
    ax1.plot(actual[:, 0], label=f'Rzeczywista ({stockSign[0]})', color='#1f77b4', linewidth=1.5)
    ax1.plot(predictions[:, 0], label=f'Predykcja ({stockSign[0]})', color='#d62728', linestyle='--', alpha=0.8)
    ax1.set_title(f'Analiza porównawcza kursu: {stockSign[0]}', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cena ($)', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # plot 2
    ax2.plot(actual[:, 1], label=f'Rzeczywista ({stockSign[1]})', color='#2ca02c', linewidth=1.5)
    ax2.plot(predictions[:, 1], label=f'Predykcja ({stockSign[1]})', color='#ff7f0e', linestyle='--', alpha=0.8)
    ax2.set_title(f'Analiza porównawcza kursu: {stockSign[1]}', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Cena ($)', fontsize=12)
    ax2.set_xlabel('Dni (okres testowy)', fontsize=12)
    ax2.legend(loc='upper left')
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show(block=True)