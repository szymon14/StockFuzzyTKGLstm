import matplotlib
import torch
import torch.nn as nn
import yfinance as yf

from utils.DataUtil import create_sequences
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from StockFuzzyTKGLstm import StockFuzzyTKGLstm
from utils.PlotUtil import paintPlot

matplotlib.use('TkAgg')  # Potrzebne na linuxa dla matplotlib
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # gpu czy cpu

## model bez gpu
batch_size = 64
seq_length = 60
hidden_dim = 256
num_layers = 2
n_fuzzy = 5
epochs = 100
lr = 0.001
dropout = 0.2
gradient_norm = 0.5

# najlepszy model (gpu)
#batch_size = 64
#seq_length = 120
#hidden_dim = 512
#num_layers = 3
#n_fuzzy = 5
#epochs = 300
#lr = 0.0001
#dropout = 0.3
#gradient_norm = 0.7

## parametry dużego modelu (gpu)
# batch_size = 64
# seq_length = 120
# hidden_dim = 512    # warstwa ukryta
# num_layers = 3        # warstaw wyjściowa
# n_fuzzy = 7           # warstwa rozmyta
# epochs = 300
# lr = 0.0001         # współczynnik uczenia się
# dropout = 0.3        # parametr wyłączania warstw sieci
# gradient_norm = 0.7   # mocniejsza normalizacja gradientu

# PRZYGOTOWANIE DANYCH
stockSign = ['AAPL', '^GSPC']  # akcje Apple oraz  Indeks S&P 500
# Dane końca dnia z okresu 6 lat
data = yf.download(stockSign, period="6y", session=None)['Close'].dropna()

# inicjalizujemy skaler, ceny będą z zakresu od 0 do 1
scaler = MinMaxScaler()
# dopasowujemy skaler do danych i przekształcamy je
scaled_data = scaler.fit_transform(data)
# dzielenie na sekwencje
X, y = create_sequences(scaled_data, seq_length)

# konwersja na tensory
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

# 80% danych do zbioru uczącego a reszta do testowego
train_size = int(len(X_tensor) * 0.8)

train_loader = DataLoader(TensorDataset(X_tensor[:train_size], y_tensor[:train_size]), batch_size=batch_size,
                          shuffle=True)

test_data = X_tensor[train_size:].to(device)
test_labels = y_tensor[train_size:].to(device)

model = StockFuzzyTKGLstm(input_dim=len(stockSign), hidden_dim=hidden_dim, output_dim=len(stockSign),
                          num_layers=num_layers, n_fuzzy=n_fuzzy, dropout=dropout).to(device)

# Uczenie
# funkcja starty, błąd średniokwadratowy (kara za duży błąd)
criterion = nn.MSELoss()
# algorytm uczący Adam (zamiast gradient descent)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
print("Zaczynamy tening używając " +  device.type)

model.train()  # Tryb trenowania
for epoch in range(epochs):
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()  # Resetowanie gradientów
        outputs = model(batch_x)  # Forward pass na GPU
        loss = criterion(outputs, batch_y)  # Obliczenie błędu
        loss.backward()  # Backpropagation

        # Zapobiega "wybuchaniu" wag modelu
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_norm)
        optimizer.step()  # Aktualizacja wag

    if (epoch + 1) % 10 == 0:
        print(f'Epoka [{epoch + 1}/{epochs}], Strata (Loss): {loss.item():.6f}')

# PREDYKCJA
model.eval()
with torch.no_grad():
    predictions = model(test_data)
    predictions_np = scaler.inverse_transform(predictions.cpu().numpy())
    actual_np = scaler.inverse_transform(test_labels.cpu().numpy())

paintPlot(actual_np, predictions_np, stockSign)