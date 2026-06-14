import torch.nn as nn
import torch

class StockFuzzyTKGLstm(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, n_fuzzy, dropout):
        super(StockFuzzyTKGLstm, self).__init__()  # Dziedziczeniez biblioteki pytorch
        self.hidden_dim = hidden_dim  # Liczba neuronów warstwy ukrytej
        self.num_layers = num_layers  # Liczba warstw wyjściowych LSTM
        self.n_fuzzy = n_fuzzy  # Liczba zbirów rozmytych
        self.input_dim = input_dim
        self.dropout = dropout

        # warstwa rozmywania
        # mu i sigma funkcji Gaussa
        self.mu = nn.Parameter(torch.linspace(0, 1, n_fuzzy).repeat(input_dim, 1))
        self.sigma = nn.Parameter(torch.ones(input_dim, n_fuzzy) * 0.2)

        # wagi TAKAGI-SUGENO
        self.consequent_weights = nn.Parameter(torch.randn(input_dim * n_fuzzy, output_dim))
        self.consequent_bias = nn.Parameter(torch.zeros(output_dim))

        # warstwa LSTM
        # input_size musi wynosić input_dim * n_fuzzy
        self.lstm = nn.LSTM(
            input_size=input_dim * n_fuzzy,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # funckcja mapująca wynik LSTM na aktywację reguł
        # mówimy, że ma redukować 256 wymiarów na input_dim * n_fuzzy = 10
        self.rule_selector = nn.Linear(hidden_dim, input_dim * n_fuzzy)

    def fuzzify(self, x):
        # potrzebujemy rozszerzyć x, aby dopasować do centrów mu
        x_expanded = x.unsqueeze(-1)

        # obliczamy funkcję Gaussa
        diff = x_expanded - self.mu
        fuzzy_out = torch.exp(-0.5 * (diff / (self.sigma + 1e-6)) ** 2)

        # spłaszczamy wymiary, aby pasowały do LSTM:
        batch_size, seq_len, _, _ = fuzzy_out.shape
        return fuzzy_out.view(batch_size, seq_len, -1)

    def forward(self, x):
        # etap rozmywania
        x_fuzzy = self.fuzzify(x)

        # inicjalizacja stanów Lstm
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # wyrzucenie informacji z sieci
        out, _ = self.lstm(x_fuzzy, (h0, c0))

        # Dim -1 dlatego, że rule_selector ma [64,10]  więc bierze 10 jako ilość wymiarów
        # out [64, 256] -rule_selector-> [64,10]
        # out to [Batch, Seq_Len, Hidden_Dim] : cały batch, -1 ostatnia sekwencja, : cała ukryta warstwa (Softmax zapewnia sumę = 1)
        rule_firing_strength = torch.softmax(self.rule_selector(out[:, -1, :]), dim=-1)

        # defuzyfikacja (Takagi-Sugeno)
        # finalna cena to suma mnożenie macierzy (siła_reguły * wagi warstwy wyjściowej) +  bias
        # [ 64 x 10 ] * [ 10 x 1 ] -> [64 x 1]
        prediction = torch.matmul(rule_firing_strength, self.consequent_weights) + self.consequent_bias

        return prediction