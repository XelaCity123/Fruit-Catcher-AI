import numpy as np

class DecisionTree:

    def __init__(self, X, y, threshold=1.0, max_depth=None):
        self.threshold = threshold  # Ganho de informação mínimo para continuar a dividir
        self.max_depth = max_depth  # Profundidade máxima da árvore
        self.attributes = list(range(len(X[0])))  # Índices dos atributos (por ex: [0, 1, 2])
        self.majority = self.majority_label(y)  # Classe maioritária para fallback
        self.tree = self.build_tree(X, y, self.attributes, depth=0)

    def build_tree(self, X, y, attributes, depth):
        # Se todas as classes forem iguais, retorna essa classe
        if all(label == y[0] for label in y):
            return y[0]

        # Parar se não houver atributos restantes ou se atingir profundidade máxima
        if not attributes or (self.max_depth is not None and depth >= self.max_depth):
            return self.majority_label(y)

        best_attr, best_gain = self._choose_best_attribute(X, y, attributes)

        # Se o ganho de informação for demasiado baixo, parar
        if best_gain < self.threshold:
            return self.majority_label(y)

        tree = {}
        values = set(x[best_attr] for x in X)  # Valores distintos do atributo escolhido
        for value in values:
            # Criar subconjunto com os exemplos que têm esse valor
            X_sub = [x for x in X if x[best_attr] == value]
            y_sub = [y[i] for i in range(len(X)) if X[i][best_attr] == value]

            if not X_sub:
                # Se não houver exemplos com esse valor, usar classe maioritária
                tree[value] = self.majority_label(y)
            else:
                # Continuar a construir a árvore com os atributos restantes
                remaining_attrs = [a for a in attributes if a != best_attr]
                tree[value] = self.build_tree(X_sub, y_sub, remaining_attrs, depth + 1)

        return (best_attr, tree)

    def majority_label(self, y):
        # Retorna a classe com mais ocorrência
        return 1 if y.count(1) >= y.count(-1) else -1

    def _entropy(self, labels):
        total = len(labels)
        if total == 0:
            return 0
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return -sum((c / total) * np.log2(c / total) for c in counts.values())

    def _information_gain(self, X, y, attr_index):
        # Entropia do conjunto original
        total_entropy = self._entropy(y)

        # Agrupa os rótulos (y) por valor do atributo em questão
        value_subsets = {}
        for features, label in zip(X, y):
            key = features[attr_index]
            value_subsets.setdefault(key, []).append(label)

        # Calcula a entropia ponderada das divisões
        total_instances = len(y)
        weighted_entropy = sum(
        (len(subset) / total_instances) * self._entropy(subset)
        for subset in value_subsets.values()
        )

        # Informação ganha é a redução de entropia
        info_gain = total_entropy - weighted_entropy
        return info_gain

    def _choose_best_attribute(self, X, y, attributes):
        gains = [
        (attr, self._information_gain(X, y, attr))
        for attr in attributes
        ]
        # Escolhe o atributo com maior ganho
        best_attr, best_gain = max(gains, key=lambda item: item[1])
        return best_attr, best_gain

    def predict(self, x):  # x é uma amostra, por exemplo: ['maçã', 'verde', 'círculo']
        node = self.tree
        while isinstance(node, tuple):
            attr, branches = node
            val = x[attr]
            if val in branches:
                node = branches[val]
            else:
                return self.majority  # fallback para valores não vistos
        return node

    def evaluate_accuracy(self, X_test, y_test):
        correct = 0
        for x, y in zip(X_test, y_test):
            if self.predict(x) == y:
                correct += 1
        return correct / len(y_test)


def train_decision_tree(X, y, test_size=0.2, threshold=0.01, max_depth=None):
    # Separar dados em treino e teste (de forma simples e sequencial)
    split_idx = int(len(X) * (1 - test_size))
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    # Treinar com dados de treino
    dt = DecisionTree(X_train, y_train, threshold=threshold, max_depth=max_depth)
    accuracy = dt.evaluate_accuracy(X_test, y_test)
    print(f"Precisão no teste: {accuracy:.1%}")

    # Retreinar com todos os dados (para uso em produção)
    return DecisionTree(X, y, threshold=threshold, max_depth=max_depth)
