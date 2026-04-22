import random

# Cria um indivíduo com genes aleatórios entre -1 e 1
def create_individual(individual_size):
    return [random.uniform(-1, 1) for _ in range(individual_size)]

# Gera uma população inicial de indivíduos
def generate_population(individual_size, population_size):
    return [create_individual(individual_size) for _ in range(population_size)]

# Função de cruzamento (reprodução) entre dois pais
def reproduce(parent1, parent2):
    # Ponto de cruzamento aleatório duplo
    crossover_pt1 = random.randint(1, len(parent1) - 3)
    crossover_pt2 = random.randint(crossover_pt1 + 1, len(parent1) - 1)

    # Cria um filho com parte dos genes do pai e parte da mãe
    child = parent1[:crossover_pt1] + parent2[crossover_pt1:crossover_pt2] + parent1[crossover_pt2:]
    return child

# Função de mutação: altera genes com base na taxa de mutação
def mutate(individual, mutation_rate, mutation_scale):
    mutated = []
    for gene in individual:
        if random.random() < mutation_rate:
            # Aplica uma alteração aleatória ao gene
            mutation = random.gauss(0, mutation_scale)
            mutated.append(gene + mutation)
        else:
            mutated.append(gene)
    return mutated

# Seleção de pais via torneio: escolhe o melhor de um grupo aleatório
def select_parent(population, fitness_function, tournament_size=5):
    tournament = random.sample(population, tournament_size)
    return max(tournament, key=fitness_function)

# Algoritmo genético principal
def genetic_algorithm(
    individual_size,
    population_size,
    fitness_function,
    target_fitness,
    generations,
    elite_rate=0.2,
    mutation_rate=0.05,
    mutation_scale=0.1
):
    # Geração da população inicial
    population = generate_population(individual_size, population_size)

    best_individual = None
    best_fitness = float('-inf')  # Inicializa com o pior fitness possível

    for g in range(generations):
        # Avalia os fitnesses de toda a população
        fitnesses = [fitness_function(ind) for ind in population]

        # Ordena a população pela aptidão (do melhor para o pior)
        population = [ind for _, ind in sorted(zip(fitnesses, population), key=lambda x: x[0], reverse=True)]
        fitnesses.sort(reverse=True)

        current_best = population[0]
        current_fitness = fitnesses[0]
        average_fitness = sum(fitnesses) / len(fitnesses)

        # Guarda o melhor indivíduo global
        if current_fitness > best_fitness:
            best_fitness = current_fitness
            best_individual = current_best

        print(f"Geração {g + 1} : Melhor Fitness = {best_fitness:.1f} | Média = {average_fitness:.1f}")

        # Termina se o objetivo foi alcançado
        if best_fitness >= target_fitness:
            break

        # Elitismo: mantém os melhores indivíduos intactos
        new_population = []
        elite_count = int(elite_rate * population_size)
        new_population.extend(population[:elite_count])

        # Gera o resto da nova população por reprodução + mutação
        while len(new_population) < population_size:
            parent1 = select_parent(population, fitness_function)
            parent2 = select_parent(population, fitness_function)

            child = reproduce(parent1, parent2)
            child = mutate(child, mutation_rate, mutation_scale)

            new_population.append(child)

        # Atualiza a população
        population = new_population

    return best_individual, best_fitness

