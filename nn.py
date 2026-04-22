import numpy as np  # type: ignore

class NeuralNetwork:

    def __init__(self, input_size, hidden_architecture, hidden_activation, output_activation):
        self.input_size = input_size
        # hidden_architecture is a tuple with the number of neurons in each hidden layer
        # e.g. (5, 2) corresponds to a neural network with 2 hidden layers in which the first has 5 neurons and the second has 2
        self.hidden_architecture = hidden_architecture
        # The activations are functions 
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation

    def compute_num_weights(self):
        # Lista com o tamanho de cada camada: entradas + escondidas + saída
        sizes = [self.input_size] + list(self.hidden_architecture) + [1]
        # Para cada ligação entre camadas: (nº entradas + 1 para o bias) * nº neurónios na camada seguinte
        total_weights = sum((in_size + 1) * out_size for in_size, out_size in zip(sizes[:-1], sizes[1:]))
        return total_weights

    def load_weights(self, weights):
        # Limita os valores dos pesos entre -2 e 2 para evitar valores extremos
        weights = np.clip(weights, -2.0, 2.0)
        w = np.array(weights)

        # Inicializa listas onde serão guardados os pesos e enviesamentos das camadas escondidas
        self.hidden_weights = []
        self.hidden_biases = []

        start_w = 0 # Índice de início da leitura de pesos
        input_size = self.input_size
        for n in self.hidden_architecture:
            # Primeiro, lê os enviesamentos (bias) dessa camada
            end_bias = start_w + n
            # Depois, lê os pesos da camada anterior para a atual
            end_weights = end_bias + input_size * n
             # Guarda os enviesamentos como vetor (1 bias por neurónio)
            self.hidden_biases.append(w[start_w:end_bias])
            # Guarda os pesos como matriz [nº entradas anteriores x nº neurónios atuais]
            self.hidden_weights.append(w[end_bias:end_weights].reshape(input_size, n))
            # Atualiza o início para a próxima iteração
            start_w = end_weights
            input_size = n # Atualiza tamanho da entrada para a próxima camada
        #lê o bias e pesos da camada de saída
        self.output_bias = w[start_w] # Um único valor
        self.output_weights = w[start_w+1:start_w+1+input_size] # Um peso por neurónio da última camada escondida

    def forward(self, x):
        x = np.array(x) # Converte a entrada numa estrutura compatível com operações matriciais
        # Passa por cada camada escondida aplicando pesos, enviesamentos e a função de ativação
        for weights, bias in zip(self.hidden_weights, self.hidden_biases):
            x = self.hidden_activation(np.dot(x, weights) + bias)
        # Calcula a saída final, com ativação binária
        return self.output_activation(np.dot(x, self.output_weights) + self.output_bias)


def create_network_architecture(input_size):
    # Função Leaky ReLU: ativa positivamente e deixa passar um pequeno valor negativo
    hidden_fn = lambda x: np.maximum(0,x)
    # Função de saída: retorna 1 se positivo, -1 se negativo
    output_fn = lambda x: 1 if x > 0 else -1 
    # Cria a rede com arquitetura (5, 2): duas camadas escondidas
    return NeuralNetwork(input_size, (16,8), hidden_fn, output_fn)
