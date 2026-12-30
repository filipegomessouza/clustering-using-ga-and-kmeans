# Data Clustering with a Hybrid Genetic Algorithm (GA + K-Means)

An **unsupervised clustering** experiment that uses a **Genetic Algorithm (GA)** as the global optimization method, accelerated by **K-Means** as a local search operator. The goal is to find good clusterings on classic datasets by evolving centroids with a GA and periodically refining them with K-Means to escape local minima more efficiently.

## Datasets

### Iris

| Property | Value |
|---|---|
| Samples | 150 |
| Features | 4 (sepal and petal length and width, in cm) |
| Classes | 3 (*Iris setosa*, *Iris versicolor*, *Iris virginica*) |
| Balance | 50 samples per class |

### Wine

| Property | Value |
|---|---|
| Samples | 178 |
| Features | 13 (alcohol, malic acid, ash, alcalinity, magnesium, phenols, flavonoids, etc.) |
| Classes | 3 (0, 1 and 2) |
| Balance | Slightly imbalanced (59, 71 and 48 samples) |

## Implementation

### Individual Representation (Chromosome)

Each individual encodes $k$ centroids concatenated into a real-valued vector:

$$\text{individual} = [c_1^{(1)}, c_1^{(2)}, \ldots, c_1^{(d)},\; c_2^{(1)}, \ldots, c_k^{(d)}]$$

where $k$ is the number of clusters and $d$ is the number of features. The dimension of the search space is $n\_dim = k \times d$.

The population size and the maximum number of iterations are derived automatically:

$$\text{size}\_\text{pop} = 3 \times n\_dim + (n\_dim \bmod 2) \qquad \text{max}\_\text{iter} = 10 \times n\_dim$$

The $+1$ added when $n\_dim$ is odd keeps the population size even, since the arithmetic crossover combines individuals in pairs. For example, Iris has $n\_dim = 12$ and $\text{size}\_\text{pop} = 36$, while Wine has $n\_dim = 39$ and $\text{size}\_\text{pop} = 118$.

The bounds of each gene correspond to the minimum and maximum of each feature in the dataset. Internally, the chromosome is stored normalized to $[0, 1]$ within these bounds, and the genetic operators act on this normalized representation.

### Genetic Operators

- **Selection**: tournament with size 3 (`selection_tournament_faster` from `scikit-opt`)
- **Crossover**: arithmetic, applied to each pair with probability 0.9 — given a random $\alpha \in [0, 1]$, the offspring are $\alpha \cdot p_1 + (1-\alpha) \cdot p_2$ and $\alpha \cdot p_2 + (1-\alpha) \cdot p_1$
- **Mutation**: Gaussian with $\mu = 0$ and $\sigma = 0.1$, applied with probability 0.01 per gene to the normalized chromosome in $[0, 1]$ (values are clipped back to that interval afterwards)

### Fitness Function

The minimized objective function is the sum of the Euclidean distances from each point to its nearest centroid:

$$f(\mathbf{x}) = \sum_{i=1}^{n} \min_{k} \| x_i - c_k \|_2$$

### K-Means as a Local Search Accelerator

During the first $\lfloor \text{max}\_\text{iter} / 10 \rfloor$ generations, one individual has its centroids refined by K-Means:

- In the **first generation**, the best individual is refined.
- In the **following generations** (up to the limit), a random individual is refined.

K-Means is initialized with the centroids of the selected individual and run until convergence. If the resulting fitness is better, the individual is replaced. This hybrid mechanism combines the global exploration of the GA with the local intensification of K-Means.

## Project Structure

```
main.py               # Command-line execution script
requirements.txt      # Project dependencies
clusters/             # Images of the generated clusters (iris.png, wine.png)
notebook/
    clustering.ipynb  # Notebook with documentation and experiments
src/
    dataset.py        # Dataset wrapper
    genetic_algorithm.py  # Hybrid GA implementation
    runner.py         # Orchestration of multiple runs
```

## Running

### Prerequisites

```bash
pip install -r requirements.txt
```

### Via script

```bash
python main.py
```

The script runs the GA **10 times** per dataset, saves the cluster plots to `clusters/` and prints a table with the aggregated metrics.

### Via notebook

Open `notebook/clustering.ipynb` and run the cells sequentially.

## Results

The GA is run 10 times per dataset. At the end, the following are reported:

- **Mean Fitness**: mean of the best fitness found in each run
- **Standard Deviation**: variability of the fitness across runs
- **Best Fitness**: lowest fitness value obtained across all runs

The clusters from the best run are visualized in 3D via PCA (needed because both datasets have more than 3 features), with centroids marked in black.

### Results Table

| Dataset | Mean Fitness | Standard Deviation | Best Fitness |
|---|---|---|---|
| iris | 96.610533 | 0.035556 | 96.559781 |
| wine | 16294.323664 | 0.219202 | 16293.844029 |

### Iris

![Iris clusters](clusters/iris.png)

### Wine

![Wine clusters](clusters/wine.png)

## Main Dependencies

| Library | Usage |
|---|---|
| `scikit-learn` | Datasets, K-Means and PCA |
| `scikit-opt` | `RCGA` base class for the Genetic Algorithm |
| `numpy` | Numerical operations |
| `matplotlib` | Cluster visualization |
| `pandas` | Results table |
