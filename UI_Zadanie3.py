import numpy as np
import matplotlib.pyplot as plt
import os

# Aktivacne funkcie a ich derivacie
class Sigmoid:
    def forward(self, vstup):
        self.vystup = 1 / (1 + np.exp(-vstup))  # Vypocet sigmoidnej funkcie
        return self.vystup

    def backward(self, grad_vystup):
        # Vypocet gradientu pre sigmoidnu funkciu
        return grad_vystup * self.vystup * (1 - self.vystup)


class Tanh:
    def forward(self, vstup):
        self.vystup = np.tanh(vstup)  # Vypocet hyperbolickej tangens funkcie
        return self.vystup

    def backward(self, grad_vystup):
        # Vypocet gradientu pre tanh funkciu
        return grad_vystup * (1 - self.vystup ** 2)


class ReLU:
    def forward(self, vstup):
        self.vystup = np.maximum(0, vstup)  # Vypocet ReLU funkcie
        return self.vystup

    def backward(self, grad_vystup):
        # Vypocet gradientu pre ReLU funkciu
        return grad_vystup * (self.vystup > 0)


# Linearna vrstva
class Linear:
    def __init__(self, velkost_vstupu, velkost_vystupu):
        # Inicializacia vah a biasov
        self.V = np.random.randn(velkost_vstupu, velkost_vystupu) * np.sqrt(2. / velkost_vstupu)
        self.b = np.zeros(velkost_vystupu)
        # Inicializacia momentovych premennych
        self.V_momentum = np.zeros_like(self.V)
        self.b_momentum = np.zeros_like(self.b)

    def forward(self, vstup):
        self.vstup = vstup  # Ulozenie vstupu pre spatny prechod
        return np.dot(vstup, self.V) + self.b  # Vypocet linearnej kombinacie vstupov

    def backward(self, grad_vystup):
        # Vypocet gradientov vah a biasov
        self.grad_V = np.dot(self.vstup.T, grad_vystup)
        self.grad_b = np.sum(grad_vystup, axis=0)
        # Vypocet gradientu vstupu pre predoslu vrstvu
        return np.dot(grad_vystup, self.V.T)

    def update_params(self, rychlost_ucenia, moment=0.0):
        # Aktualizacia vah s momentom
        self.V_momentum = moment * self.V_momentum - rychlost_ucenia * self.grad_V
        self.V += self.V_momentum
        # Aktualizacia biasov s momentom
        self.b_momentum = moment * self.b_momentum - rychlost_ucenia * self.grad_b
        self.b += self.b_momentum


# Chybova funkcia strednej stvorcovej chyby (Mean Squared Error)
class MSELoss:
    def forward(self, predikcia, ciel):
        self.predikcia = predikcia  # Ulozenie predikcie pre spatny prechod
        self.ciel = ciel  # Ulozenie ciela pre spatny prechod
        return np.mean((predikcia - ciel) ** 2)  # Vypocet MSE chyby

    def backward(self):
        # Vypocet gradientu chybovej funkcie
        return 2 * (self.predikcia - self.ciel) / self.ciel.size


# Model neuronovej siete
class NeuralNetwork:
    def __init__(self, vrstvy):
        self.vrstvy = vrstvy  # Zoznam vrstiev v sieti

    def forward(self, vstup):
        for vrstva in self.vrstvy:
            vstup = vrstva.forward(vstup)  # Prechod vstupu cez jednotliv. vrst.
        return vstup  # Vystup siete

    def backward(self, grad_chyby):
        for vrstva in reversed(self.vrstvy):
            grad_chyby = vrstva.backward(grad_chyby)  # Spatny prechod cez vrst.

    def update_params(self, rychlost_ucenia, moment=0.0):
        for vrstva in self.vrstvy:
            if isinstance(vrstva, Linear):
                vrstva.update_params(rychlost_ucenia, moment)  # Aktualizacia parametrov linearnych vrstiev


# Funkcia na ziskanie datasetu pre dany problem
def ziskaj_dataset(problem):
    if problem == 'AND':
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Vstupne data pre AND
        y = np.array([[0], [0], [0], [1]])  # Cielove hodnoty pre AND
    elif problem == 'OR':
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Vstupne data pre OR
        y = np.array([[0], [1], [1], [1]])  # Cielove hodnoty pre OR
    elif problem == 'XOR':
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # Vstupne data pre XOR
        y = np.array([[0], [1], [1], [0]])  # Cielove hodnoty pre XOR
    else:
        raise ValueError('Neznamy typ problemu')
    return X, y


# Trenovanie neuronovej siete na danom probleme
def train_model(problem='XOR', skryte_vrstvy=1, rychlosti_ucenia=[0.1, 0.05, 0.01], momenty=[0.0, 0.5, 0.9, 0.99], epochy=500):
    X, y = ziskaj_dataset(problem)  # Ziskanie datasetu pre dany problem
    for rychlost_ucenia in rychlosti_ucenia:
        for moment in momenty:
            # Vytvorenie modelu
            vrstvy = []
            velkost_vstupu = X.shape[1]
            velkost_skrytej_vrstvy = 4
            velkost_vystupu = 1

            # Vstupna vrstva do prvej skrytej vrstvy
            vrstvy.append(Linear(velkost_vstupu, velkost_skrytej_vrstvy))
            vrstvy.append(Tanh())

            # Dalsie skryte vrstvy, ak su specifikovane
            for _ in range(skryte_vrstvy - 1):
                vrstvy.append(Linear(velkost_skrytej_vrstvy, velkost_skrytej_vrstvy))
                vrstvy.append(Tanh())

            # Skryta vrstva do vystupnej vrstvy
            vrstvy.append(Linear(velkost_skrytej_vrstvy, velkost_vystupu))
            vrstvy.append(Sigmoid())

            model = NeuralNetwork(vrstvy)
            funkcia_chyby = MSELoss()

            # Trenovacia slucka
            historia_chyby = []
            for epocha in range(epochy):
                # Dopredny prechod
                predikcie = model.forward(X)
                # Vypocet chyby
                chyba = funkcia_chyby.forward(predikcie, y)
                historia_chyby.append(chyba)
                # Spatny prechod
                grad_chyby = funkcia_chyby.backward()
                model.backward(grad_chyby)
                # Aktualizacia parametrov
                model.update_params(rychlost_ucenia, moment)

                # Vypisanie chyby kazdych 50 epoch
                if (epocha + 1) % 50 == 0:
                    print(f'Problem: {problem}, Skryte vrstvy: {skryte_vrstvy}, Rychlost ucenia: {rychlost_ucenia}, Moment: {moment}')
                    print(f'Epocha {epocha + 1}/{epochy}, Chyba: {chyba:.4f}')

            # Po trenovani, vypis finalnej predikcie
            finalne_predikcie = model.forward(X)
            print("\nFinalne predikcie:")
            for i in range(len(X)):
                print(f"Vstup: {X[i]}, Predikovane: {finalne_predikcie[i][0]:.4f}, Ciel: {y[i][0]}")

            # Vykreslenie grafu chyby
            plt.figure()
            plt.plot(historia_chyby)
            plt.title(f'Problem: {problem}, Skryte vrstvy: {skryte_vrstvy}, LR: {rychlost_ucenia}, Moment: {moment}')
            plt.xlabel('Epocha')
            plt.ylabel('Chyba')

            # Ulozenie grafu do priecinka
            cesta_priecinok = 'C:/Users/nikola/Desktop/grafyUI'
            if not os.path.exists(cesta_priecinok):
                os.makedirs(cesta_priecinok)

            # Ulozenie grafu
            nazov_suboru = f'{problem}_vrstvy{skryte_vrstvy}_LR{rychlost_ucenia}_moment{moment}.png'
            cesta = os.path.join(cesta_priecinok, nazov_suboru)
            plt.savefig(cesta)
            plt.close()
            print(f'Graf ulozeny do suboru: {cesta}')
            print('-' * 50)


if __name__ == "__main__":
    problemy = ['AND', 'OR', 'XOR']  # Zoznam problemov
    skryte_vrstvy_moznosti = [1, 2]  # Pocet skrytych vrstiev
    for problem in problemy:
        for skryte_vrstvy in skryte_vrstvy_moznosti:
            print(f"\nTrenovanie na probleme {problem} s {skryte_vrstvy} skryt. vrst.:")
            if problem == 'XOR':
                # Pre XOR problem - rozne rychlosti ucenia a momenty
                train_model(problem=problem, skryte_vrstvy=skryte_vrstvy, rychlosti_ucenia=[0.1, 0.05, 0.01], momenty=[0.0, 0.5, 0.9, 0.99], epochy=500)
            else:
                train_model(problem=problem, skryte_vrstvy=skryte_vrstvy, rychlosti_ucenia=[0.05], momenty=[0.99], epochy=500)