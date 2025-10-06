import numpy as np
import random
import networkx as nx
from math import comb
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
import matplotlib.pyplot as plt 

class QBABC:
    def __init__(self, graph, populationsize=100, maxiterations=500,
                 employedratio=0.5, onlookerratio=0.5, scoutlimit=10):
        self.graph = graph
        self.nnodes = len(graph.nodes)
        self.nedges = len(graph.edges)
        self.populationsize = populationsize
        self.maxiterations = maxiterations
        self.employedratio = employedratio
        self.onlookerratio = onlookerratio
        self.scoutlimit = scoutlimit

        self.qosweights = [0.3, 0.2, 0.2, 0.15, 0.15]

        self.edges = list(graph.edges)
        self.edgeweights = self.calculateedgeweights()

        self.population = []
        self.counters = []
        self.fitnessvalues = []

    def calculateedgeweights(self):
        c = 3e8
        beta = 1.0
        weights = {}
        for edge in self.edges:
            u, v = edge
            if 'pos' in self.graph.nodes[u] and 'pos' in self.graph.nodes[v]:
                posu = self.graph.nodes[u]['pos']
                posv = self.graph.nodes[v]['pos']
                dist = np.sqrt((posu[0] - posv[0])**2 + (posu[1] - posv[1])**2)
            else:
                dist = random.uniform(50, 200)

            cost = beta * dist
            delay = dist / (1.5 * c) + random.uniform(0, 1/90)
            packetloss = random.uniform(0, 1)
            jitter = random.uniform(0, 1/13)
            bandwidth = random.uniform(0, 1/260)

            weight = (self.qosweights[0] * cost +
                      self.qosweights[1] * delay +
                      self.qosweights[2] * packetloss +
                      self.qosweights[3] * jitter -
                      self.qosweights[4] * bandwidth)
            weights[edge] = weight
        return weights

    def spanningtreehitrate(self):
        if self.nnodes < 2:
            return 0, 0, 0
        combinations = comb(self.nedges, self.nnodes - 1)
        if not nx.is_connected(self.graph):
            numberofspanningtrees = 0
        else:
            laplacian = nx.laplacian_matrix(self.graph).toarray()
            cofactor = laplacian[1:,1:]
            try:
                numberofspanningtrees = int(round(abs(np.linalg.det(cofactor))))
            except np.linalg.LinAlgError:
                numberofspanningtrees = 0
        shr = numberofspanningtrees / combinations if combinations > 0 else 0
        return shr, combinations, numberofspanningtrees

    def qrnginitialize(self):
        individual = np.zeros(self.nedges, dtype=int)
        if self.nnodes < 2:
            return individual
        n = int(np.ceil(np.log2(self.nedges))) if self.nedges > 0 else 0
        if n == 0:
            return individual

        qc = QuantumCircuit(n, n)
        qc.h(range(n))
        qc.measure(range(n), range(n))

        simulator = AerSimulator()
        compiled_circuit = transpile(qc, simulator)
        job = simulator.run(compiled_circuit, shots=100)
        result = job.result()
        counts = result.get_counts()
        keys = list(counts.keys())

        count = 0
        idx = 0
        while count < self.nnodes - 1 and idx < len(keys):
            s = int(keys[idx], 2)
            idx += 1
            if s < self.nedges and individual[s] == 0:
                individual[s] = 1
                count += 1

        currentones = np.sum(individual)
        if currentones < self.nnodes - 1:
            zeroindices = [i for i in range(self.nedges) if individual[i] == 0]
            needed = self.nnodes - 1 - currentones
            additional = random.sample(zeroindices, min(needed, len(zeroindices)))
            for idx in additional:
                individual[idx] = 1
        elif currentones > self.nnodes - 1:
            oneindices = [i for i in range(self.nedges) if individual[i] == 1]
            excess = currentones - (self.nnodes - 1)
            toremove = random.sample(oneindices, min(excess, len(oneindices)))
            for idx in toremove:
                individual[idx] = 0
        return individual

    def isfeasible(self, individual):
        if self.nnodes < 2:
            return np.sum(individual) == 0
        if np.sum(individual) != self.nnodes - 1:
            return False
        selectededges = [self.edges[i] for i in range(len(individual)) if individual[i] == 1]
        if not selectededges:
            return False
        tempgraph = nx.Graph()
        tempgraph.add_edges_from(selectededges)
        try:
            isconnected = nx.is_connected(tempgraph)
            hasallnodes = (set(tempgraph.nodes) == set(self.graph.nodes))
            return isconnected and hasallnodes
        except:
            return False

    def calculatefitness(self, individual):
        if self.isfeasible(individual):
            fitness = sum(self.edgeweights[self.edges[i]] for i in range(len(individual)) if individual[i] == 1)
        else:
            fitness = sum(self.edgeweights.values())
        return fitness

    def improvedreplacementstrategy(self, original, newsolution):
        if self.isfeasible(newsolution):
            infeasible_exists = any(not self.isfeasible(ind) for ind in self.population)
            if infeasible_exists:
                return newsolution
            newfitness = self.calculatefitness(newsolution)
            originalfitness = self.calculatefitness(original)
            population_tuples = tuple(tuple(ind) for ind in self.population)
            isduplicate = tuple(newsolution) in population_tuples
            if newfitness < originalfitness and not isduplicate:
                return newsolution
            else:
                return original
        else:
            try:
                original_idx = -1
                for i, ind in enumerate(self.population):
                    if np.array_equal(ind, original):
                        original_idx = i
                        break
                if original_idx == -1:
                    return original
                counter = self.counters[original_idx]
            except (ValueError, IndexError):
                return original
            sorted_indices = np.argsort(counter)
            for i in range(len(sorted_indices) - 1):
                j = sorted_indices[i]
                k = sorted_indices[i + 1]
                if original[j] != original[k]:
                    newmodified = original.copy()
                    newmodified[j], newmodified[k] = original[k], original[j]
                    if self.isfeasible(newmodified):
                        newfitness = self.calculatefitness(newmodified)
                        originalfitness = self.calculatefitness(original)
                        if newfitness < originalfitness:
                            return newmodified
            return original

    def employedbeesearch(self):
        newpopulation = []
        for i in range(len(self.population)):
            individual = self.population[i]
            k = random.randint(0, len(self.population) - 1)
            while k == i and len(self.population) > 1:
                k = random.randint(0, len(self.population) - 1)
            partner = self.population[k] if k < len(self.population) else individual
            newsolution = self.createoffspring(individual, partner, "AND")
            result = self.improvedreplacementstrategy(individual, newsolution)
            newpopulation.append(result)
        self.population = newpopulation

    def onlookerbeesearch(self):
        if not self.population:
            return
        fitnessvalues = [self.calculatefitness(ind) for ind in self.population]
        if not fitnessvalues:
            return
        bestidx = np.argmin(fitnessvalues)
        queen = self.population[bestidx]
        newpopulation = []
        for individual in self.population:
            solutionor = self.createoffspring(individual, queen, "OR")
            solutionand = self.createoffspring(individual, queen, "AND")
            fitnessor = self.calculatefitness(solutionor)
            fitnessand = self.calculatefitness(solutionand)
            newsolution = solutionor if fitnessor < fitnessand else solutionand
            result = self.improvedreplacementstrategy(individual, newsolution)
            newpopulation.append(result)
        self.population = newpopulation

    def scouterbeesearch(self):
        for i in range(len(self.population)):
            if not self.isfeasible(self.population[i]):
                self.population[i] = self.qrnginitialize()

    def createoffspring(self, parent1, parent2, operation):
        if self.nnodes < 2:
            return parent1.copy()
        if operation == "AND":
            result = parent1 & parent2
        elif operation == "OR":
            result = parent1 | parent2
        else:
            result = parent1.copy()
        currentones = np.sum(result)
        if currentones < self.nnodes - 1:
            zeroindices = [i for i in range(self.nedges) if result[i] == 0]
            needed = self.nnodes - 1 - currentones
            additional = random.sample(zeroindices, min(needed, len(zeroindices)))
            for idx in additional:
                result[idx] = 1
        elif currentones > self.nnodes - 1:
            oneindices = [i for i in range(self.nedges) if result[i] == 1]
            excess = currentones - (self.nnodes - 1)
            toremove = random.sample(oneindices, min(excess, len(oneindices)))
            for idx in toremove:
                result[idx] = 0
        return result

    def initializepopulation(self):
        self.population = []
        self.counters = []
        for _ in range(self.populationsize):
            individual = self.qrnginitialize()
            self.population.append(individual)
            counter = np.ones(self.nedges)
            self.counters.append(counter)

    def updatecounters(self):
        for i in range(min(len(self.population), len(self.counters))):
            individual = self.population[i]
            for j in range(self.nedges):
                if self.isfeasible(individual):
                    if individual[j] == 0:
                        self.counters[i][j] = max(0, self.counters[i][j] - 1)
                    else:
                        self.counters[i][j] = 1
                else:
                    self.counters[i][j] = max(0, self.counters[i][j] - 1)

    def optimize(self):
        print("Initializing QBABC Algorithm...")
        self.initializepopulation()
        self.fitnessvalues = [self.calculatefitness(ind) for ind in self.population]
        print(f"Initial population {len(self.population)} individuals")
        print(f"Network {self.nnodes} nodes, {self.nedges} edges")
        shr, totalcombinations, numspanningtrees = self.spanningtreehitrate()
        print(f"Number of spanning trees (Kirchhoff's): {numspanningtrees}")
        print(f"Spanning Tree Hit Rate (SHR): {shr:.4f}")

        bestfitnesshistory = []
        feasiblecounthistory = []
        for iteration in range(self.maxiterations):
            self.updatecounters()
            self.employedbeesearch()
            self.onlookerbeesearch()
            self.scouterbeesearch()
            self.fitnessvalues = [self.calculatefitness(ind) for ind in self.population]
            bestfitness = min(self.fitnessvalues) if self.fitnessvalues else float('inf')
            bestfitnesshistory.append(bestfitness)
            feasiblecount = sum(1 for ind in self.population if self.isfeasible(ind))
            feasiblecounthistory.append(feasiblecount)
            if iteration % 10 == 0 or iteration == self.maxiterations - 1:
                print(f"Iter {iteration:3d} Best {bestfitness:.4f}, Feasible {feasiblecount}/{self.populationsize}")

        return bestfitnesshistory, feasiblecounthistory

    def getbestsolutions(self, nsolutions=1):
        solutions_with_fitness = []
        for i, individual in enumerate(self.population):
            if self.isfeasible(individual):
                fitness = self.calculatefitness(individual)
                selectededges = [self.edges[j] for j in range(len(individual)) if individual[j] == 1]
                solutions_with_fitness.append({
                    'fitness': fitness,
                    'individual': individual.copy(),
                    'selectededges': selectededges,
                    'index': i
                })
        solutions_with_fitness.sort(key=lambda x: x['fitness'])
        return solutions_with_fitness[:nsolutions]

if __name__ == "__main__":
    vanet = nx.Graph()
    positions = {
        0: (0, 0),
        1: (1, 2),
        2: (3, 1),
        3: (4, 3),
        4: (6, 2),
        5: (5, 0)
    }
    for node, pos in positions.items():
        vanet.add_node(node, pos=pos)

    edges = [(0,1),(1,2),(2,3),(3,4),(4,5),(0,5),(1,3),(2,4)]
    vanet.add_edges_from(edges)

    qbabc = QBABC(vanet, populationsize=30, maxiterations=100)
    fitness_history, feasible_history = qbabc.optimize()

    best_solutions = qbabc.getbestsolutions(1)
    if best_solutions:
        best = best_solutions[0]
        print("\n Best fitness found:", best['fitness'])
        print("Edges in best solution:", best['selectededges'])
    else:
        print("\n No feasible solution found.")

    plt.figure(figsize=(10,5))
    plt.plot(fitness_history, label="Best Fitness")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness Value")
    plt.title("QBABC Convergence Curve")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(feasible_history, label="Feasible Solutions Count", color='green')
    plt.xlabel("Iteration")
    plt.ylabel("Number of Feasible Individuals")
    plt.title("Feasible Solutions Over Iterations")
    plt.legend()
    plt.grid(True)
    plt.show()

    if best_solutions:
        plt.figure(figsize=(8,6))
        nx.draw(vanet, pos=positions, with_labels=True, node_color='skyblue', node_size=700)
        nx.draw_networkx_edges(vanet, pos=positions, edgelist=best['selected_edges'], edge_color='red', width=3)
        plt.title("VANET Graph with Selected Best Solution Edges")
        plt.show()
