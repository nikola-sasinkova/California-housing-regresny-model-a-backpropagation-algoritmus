import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing  # Nacitanie datasetu
from sklearn.model_selection import train_test_split  # Rozdelenie datasetu
from sklearn.preprocessing import StandardScaler, MinMaxScaler  # Normalizacia dat
from sklearn.metrics import mean_squared_error

import os

# Nastavenie nahodnych semien pre reprodukovatelnost
torch.manual_seed(42)
np.random.seed(42)

# Nacitanie datasetu o byvani v Kalifornii pomocou scikit-learn
data = fetch_california_housing()

# Oddelenie vstupnych udajov (X) a cielovych hodnot (y)
X = data.data  # Vstupne udaje
y = data.target  # Cielove hodnoty (stredna cena domu)

# Rozdelenie datasetu na treningovu a testovaciu mnozinu v pomere 80% trening, 20% testovanie
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalizacia vstupnych udajov
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

# Normalizacia cielovych hodnot (stredna cena domu)
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

# Vytvorenie vlastnej triedy Dataset zdedenej z torch.utils.data.Dataset
class CaliforniaHousingDataset(Dataset):
    def __init__(self, X, y):
        # Inicializacia datasetu, ulozenie vstupov a cielovych hodnot
        self.X = torch.tensor(X, dtype=torch.float32)  # Prevedenie na tenzory typu float32
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        # Vrati pocet vzoriek v datasete
        return len(self.y)

    def __getitem__(self, idx):
        # Vrati jednu vzorku (vstupy a cielovu hodnotu) na danom indexe
        return self.X[idx], self.y[idx]

# Vytvorenie treningoveho a testovacieho datasetu
train_dataset = CaliforniaHousingDataset(X_train, y_train)
test_dataset = CaliforniaHousingDataset(X_test, y_test)

# Definovanie hyperparametrov
velkost_batchu = 64  # Velkost davky
# velkost_batchu = 32
# velkost_batchu = 128

pocet_vstupov = X_train.shape[1]  # Pocet vstupnych vlastnosti (8)
pocet_vystupov = 1  # Jeden vystup (stredna cena domu)
# pocet_epoch = 1000
pocet_epoch = 500
# pocet_epoch = 1500

# Vytvorenie DataLoaderov pre treningovy a testovaci dataset
train_loader = DataLoader(train_dataset, batch_size=velkost_batchu, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=velkost_batchu, shuffle=False)

# Definovanie neuronovej siete ako triedy zdedenej z nn.Module
class NeuralNetwork(nn.Module):
    def __init__(self, pocet_vstupov, pocet_vystupov, velkosti_skrytych_vrstiev, aktivacna_funkcia):
        super(NeuralNetwork, self).__init__()
        layers = []
        input_size = pocet_vstupov
        for hidden_size in velkosti_skrytych_vrstiev:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(aktivacna_funkcia)
            input_size = hidden_size
        layers.append(nn.Linear(input_size, pocet_vystupov))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# Definovanie funkcie straty
criterion = nn.MSELoss()

# Definovanie velkosti skrytych vrstiev
# velkosti_skrytych_vrstiev = [16]  # Jedna skryta vrstva so 16 neuronmi
# velkosti_skrytych_vrstiev = [32, 16]  # Dve skryte vrstvy s 32 a 16 neuronmi
velkosti_skrytych_vrstiev = [64, 32, 16]  # Tri skryte vrstvy so 64, 32 a 16 neuronmi
# velkosti_skrytych_vrstiev = [256, 128, 64]

# Vyber aktivacnej funkcie
aktivacna_funkcia = nn.ReLU()
# aktivacna_funkcia = nn.Tanh()
# aktivacna_funkcia = nn.Sigmoid()

# Funkcia na vytvorenie modelu
def create_model():
    model = NeuralNetwork(pocet_vstupov, pocet_vystupov, velkosti_skrytych_vrstiev, aktivacna_funkcia)
    return model

# Funkcia pre trening modelu
def train_model(model, optimizer, pocet_epoch, train_loader, test_loader, nazov_suboru):
    # Inicializacia zoznamov pre uchovavanie chyb
    trenovacie_chyby = []
    testovacie_chyby = []

    # Subor na zapis
    with open(nazov_suboru, 'w') as f:
        f.write('Epocha,Trenovacia_chyba,Testovacia_chyba,RMSE_Dollars\n')

        for epoch in range(pocet_epoch):
            model.train()  # Nastavim model do treningoveho rezimu
            celkova_trenovacia_chyba = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()  # Nulujem gradienty
                y_pred = model(X_batch)  # Predikcia modelu
                y_batch = y_batch.view(-1, 1)  # Zabezpecenie spravneho tvaru
                loss = criterion(y_pred, y_batch)  # Vypocet chyby

                # Kontrola na NaN
                if torch.isnan(loss):
                    print(f'Chyba!!! {epoch + 1}')
                    return trenovacie_chyby, testovacie_chyby, np.nan

                loss.backward()  # Spat

                # Gradient
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()  # Aktualizacia vah
                celkova_trenovacia_chyba += loss.item() * X_batch.size(0)  # Sucet chyby pre celu davku

            priemerna_trenovacia_chyba = celkova_trenovacia_chyba / len(train_loader.dataset)
            trenovacie_chyby.append(priemerna_trenovacia_chyba)  # Ulozenie priemernej treningovej chyby

            # Vyhodnotenie na testovacej mnozine
            model.eval()  # Nastavenie modelu do evaluacneho rezimu
            celkova_testovacia_chyba = 0
            y_true_list = []
            y_pred_list = []
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    y_pred = model(X_batch)
                    y_batch = y_batch.view(-1, 1)
                    loss = criterion(y_pred, y_batch)

                    # Kontrola na NaN
                    if torch.isnan(loss):
                        print(f'Chyba!!! {epoch + 1}')
                        return trenovacie_chyby, testovacie_chyby, np.nan

                    celkova_testovacia_chyba += loss.item() * X_batch.size(0)

                    # Pre vypocet chyby v dolaroch
                    y_pred_list.extend(y_pred.cpu().numpy())
                    y_true_list.extend(y_batch.cpu().numpy())

            priemerna_testovacia_chyba = celkova_testovacia_chyba / len(test_loader.dataset)
            testovacie_chyby.append(priemerna_testovacia_chyba)  # Ulozenie priemernej testovacej chyby

            # Vypocet RMSE v dolaroch
            y_pred_unscaled = scaler_y.inverse_transform(y_pred_list)
            y_true_unscaled = scaler_y.inverse_transform(y_true_list)

            # Kontrola na NaN
            if np.isnan(y_pred_unscaled).any() or np.isnan(y_true_unscaled).any():
                print(f'Chyba!!! {epoch + 1}')
                return trenovacie_chyby, testovacie_chyby, np.nan

            rmse_dollars = np.sqrt(mean_squared_error(y_true_unscaled, y_pred_unscaled)) * 100000  # Hodnota v dolaroch

            # Zapisanie chyby pre danu epochu do suboru
            f.write(f'{epoch + 1},{priemerna_trenovacia_chyba},{priemerna_testovacia_chyba},{rmse_dollars}\n')

            # Vypisanie chyby pre danu epochu
            if (epoch + 1) % 100 == 0 or epoch == 0 or epoch == pocet_epoch - 1:
                print(
                    f'Epocha {epoch + 1}/{pocet_epoch}, Trenovacia chyba: {priemerna_trenovacia_chyba:.4f}, '
                    f'Testovacia chyba: {priemerna_testovacia_chyba:.4f}, RMSE v dolaroch: {rmse_dollars:.2f}')

    # Po treningu vratim posledne RMSE v dolaroch
    return trenovacie_chyby, testovacie_chyby, rmse_dollars

# Funkcia na ulozenie hyperparametrov do suboru
def uloz_hyperparametre(nazov_suboru, hyperparametre):
    with open(nazov_suboru, 'w') as f:
        for key, value in hyperparametre.items():
            f.write(f'{key}: {value}\n')

# Slovnik hyperparametrov
hyperparametre = {
    'velkost_batchu': velkost_batchu,
    'pocet_epoch': pocet_epoch,
    'velkosti_skrytych_vrstiev': velkosti_skrytych_vrstiev,
    'aktivacna_funkcia': aktivacna_funkcia.__class__.__name__,
    'learning_rate_sgd': 0.01,
    'learning_rate_sgdm': 0.01,
    'momentum': 0.9,
    'learning_rate_adam': 0.001
}

# Ulozim hyperparametre do suboru
uloz_hyperparametre('hyperparametre.txt', hyperparametre)

# Vypisanie hyperparametrov na zaciatku treningu
print('Hyperparametre:')
for key, value in hyperparametre.items():
    print(f'{key}: {value}')

# Trening s optimalizacnym algoritmom SGD
model_sgd = create_model()
learning_rate_sgd = hyperparametre['learning_rate_sgd']
optimizer_sgd = optim.SGD(model_sgd.parameters(), lr=learning_rate_sgd)

print('\nTrénovanie modelu s optimalizačným algoritmom SGD')
trenovacie_chyby_sgd, testovacie_chyby_sgd, rmse_sgd = train_model(model_sgd, optimizer_sgd, pocet_epoch, train_loader,
                                                             test_loader, 'vysledky_sgd.csv')

# Trening s optimalizacnym algoritmom SGD s momentom
model_sgdm = create_model()
learning_rate_sgdm = hyperparametre['learning_rate_sgdm']
momentum = hyperparametre['momentum']
optimizer_sgdm = optim.SGD(model_sgdm.parameters(), lr=learning_rate_sgdm, momentum=momentum)

print('\nTrénovanie modelu s optimalizačným algoritmom SGD s momentom')
trenovacie_chyby_sgdm, testovacie_chyby_sgdm, rmse_sgdm = train_model(model_sgdm, optimizer_sgdm, pocet_epoch, train_loader,
                                                               test_loader, 'vysledky_sgdm.csv')

# Trening s optimalizacnym algoritmom ADAM
model_adam = create_model()
learning_rate_adam = hyperparametre['learning_rate_adam']
optimizer_adam = optim.Adam(model_adam.parameters(), lr=learning_rate_adam)

print('\nTrénovanie modelu s optimalizačným algoritmom ADAM')
trenovacie_chyby_adam, testovacie_chyby_adam, rmse_adam = train_model(model_adam, optimizer_adam, pocet_epoch, train_loader,
                                                               test_loader, 'vysledky_adam.csv')

cesta_grafy = 'C:/Users/nikola/Desktop/grafyUI2'
if not os.path.exists(cesta_grafy):
    os.makedirs(cesta_grafy)

# Vykreslenie grafu treningovych chyb pre kazdy optimalizacny algoritmus
plt.figure(figsize=(10, 6))
plt.plot(trenovacie_chyby_sgd, label='SGD')
plt.plot(trenovacie_chyby_sgdm, label='SGD s momentom')
plt.plot(trenovacie_chyby_adam, label='ADAM')
plt.xlabel('Epocha')
plt.ylabel('Tréningová chyba (MSE)')
plt.title('Tréningová chyba počas tréningu')
plt.legend()
plt.grid(True)
# Ulozenie grafu
plt.savefig(os.path.join(cesta_grafy, 'trenovacia_chyba.png'))
plt.show()

# Vykreslenie grafu testovacich chyb pre kazdy optimalizacny algoritmus
plt.figure(figsize=(10, 6))
plt.plot(testovacie_chyby_sgd, label='SGD')
plt.plot(testovacie_chyby_sgdm, label='SGD s momentom')
plt.plot(testovacie_chyby_adam, label='ADAM')
plt.xlabel('Epocha')
plt.ylabel('Testovacia chyba (MSE)')
plt.title('Testovacia chyba počas tréningu')
plt.legend()
plt.grid(True)
# Ulozenie grafu
plt.savefig(os.path.join(cesta_grafy, 'testovacia_chyba.png'))
plt.show()

# Porovnanie RMSE v dolaroch pre kazdy optimalizacny algoritmus
rmse_values = [rmse_sgd, rmse_sgdm, rmse_adam]
optimizer_names = ['SGD', 'SGD s momentom', 'ADAM']

# Vykreslenie stlpcoveho grafu porovnavajuceho RMSE v dolaroch
plt.figure(figsize=(8, 6))
plt.bar(optimizer_names, rmse_values, color=['blue', 'green', 'red'])
plt.xlabel('Optimalizačný algoritmus')
plt.ylabel('RMSE v dolároch')
plt.title('Porovnanie RMSE v dolároch pre každý optimalizačný algoritmus')
plt.grid(True)
# Ulozenie grafu
plt.savefig(os.path.join(cesta_grafy, 'porovnanie_rmse.png'))
plt.show()

# Vypisanie konecnych RMSE v dolaroch pre kazdy algoritmus
print(f"\nKonečné RMSE v dolároch pre každý optimalizačný algoritmus:")
print(f"SGD: {rmse_sgd:.2f} $")
print(f"SGD s momentom: {rmse_sgdm:.2f} $")
print(f"ADAM: {rmse_adam:.2f} $")