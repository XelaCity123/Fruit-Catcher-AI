# 🍎 Fruit Catcher AI (Neural Network + Genetic Algorithm)

Projeto de Inteligência Artificial que consiste no desenvolvimento de um agente autónomo capaz de jogar o jogo **Fruit Catcher**, utilizando uma **rede neuronal feed-forward otimizada com algoritmo genético** e um **classificador baseado em árvore de decisão**.

---

## 📌 Descrição

O objetivo deste projeto é explorar técnicas de Machine Learning para controlar um agente num ambiente dinâmico.

O agente deve:
- Apanhar frutas boas
- Evitar bombas (disfarçadas de frutas)

Para isso, foram implementados dois componentes principais:
- Um **classificador (Decision Tree)** para identificar frutas seguras  
- Um **controlador baseado em rede neuronal**, cujos pesos são otimizados através de um **algoritmo genético** :contentReference[oaicite:0]{index=0}  

---

## 🧠 Abordagem

### 🌳 Decision Tree
- Classifica objetos como fruta (`1`) ou bomba (`-1`)
- Baseado em atributos:
  - Nome
  - Cor
  - Forma
- Utiliza **information gain** para construir a árvore

### 🧬 Algoritmo Genético
- Evolui os pesos da rede neuronal
- Inclui:
  - Seleção (elitismo)
  - Crossover
  - Mutação
- Avaliação através de função de fitness baseada no desempenho no jogo

### 🤖 Rede Neuronal
- Inicialmente um **perceptron**
- Evolução para rede **feed-forward com camada escondida**
- Entrada: vetor de estado com 10 variáveis
- Saída: ação (-1 esquerda, +1 direita)

---

## 🎮 Mecânica do Jogo

- Um cesto move-se horizontalmente
- Frutas e bombas caem do topo
- O jogo termina quando:
  - Uma bomba é apanhada
  - Ou após um número fixo de passos

Estado do jogo:
- Posição do cesto
- Informação sobre os 3 objetos mais próximos

---

## 🚀 Como executar

### ▶️ Jogar com interface gráfica
```bash
python main.py
```

### 🧬 Treinar o agente
```bash
python main.py --train --population 100 --generations 100
```

### ⚡ Executar sem gráficos
```bash
python main.py --headless
```

---

## 📁 Estrutura do projeto

```
.
├── main.py        # Interface principal
├── game.py        # Motor do jogo
├── dt.py          # Decision Tree
├── nn.py          # Rede neuronal
├── genetic.py     # Algoritmo genético
├── best_individual.txt
└── README.md
```

---

## 🧪 Funcionalidades

- Treino de classificador (Decision Tree)
- Evolução de redes neuronais
- Simulação do jogo
- Avaliação de desempenho (fitness)

---

## 📚 Conceitos utilizados

- Inteligência Artificial  
- Machine Learning  
- Redes Neuronais  
- Algoritmos Genéticos  
- Árvores de Decisão  
- Otimização  

---

## 🛠️ Tecnologias

- Python  
- NumPy  
- Pygame  

---

## 🧪 Avaliação

O projeto foi avaliado com base em:
- Correção da Decision Tree  
- Implementação da Rede Neuronal  
- Implementação do Algoritmo Genético  
- Performance do agente no jogo  
- Criatividade :contentReference[oaicite:1]{index=1}  

---

## 👨‍💻 Autor(es)

- Alexandre Duarte
- Rafael Costa

---

## 📄 Licença

Projeto desenvolvido para fins académicos.
