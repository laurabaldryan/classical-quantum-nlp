# From Classical NLP to Quantum NLP

This repository contains the implementation used for a text-classification project comparing classical and quantum NLP approaches across vector-based and graph-based models.

The classification task uses three event categories:

- Military Conflict
- Diplomatic Event
- Economic Sanction

## Project Structure

```text
.
├── 3-qubit_pilot_implementation.py
├── classical_graph_nlp.py
├── classical_vector_nlp.py
├── quantum_graph_nlp.py
├── quantum_vector_nlp.py
├── event_dataset_50.csv
├── event_dataset_100.csv
├── event_dataset_200.csv
├── event_dataset_500.csv
└── README.md
```

The local development environment (`.venv`) and the GloVe embedding file are intentionally not included in the repository.

## Models

### Classical Vector NLP

`classical_vector_nlp.py`

Each sentence is represented as a single vector using pretrained 50-dimensional GloVe word embeddings. Word vectors are averaged to create the sentence representation.

The model is evaluated using the following representation dimensions:

- 50
- 16
- 8
- 4

Lower-dimensional representations are produced using a fixed random projection.

### Quantum Vector NLP

`quantum_vector_nlp.py`

The classical sentence vectors are prepared in the same way as in the classical vector model and are then encoded into quantum states using amplitude encoding.

The quantum circuit uses parameterized rotations, CNOT entanglement, a Quantum Fourier Transform, and Pauli-X expectation measurements. The measured quantum features are passed to a classical linear classifier.

For amplitude encoding, vectors are padded to the nearest power of two when necessary.

### Classical Graph NLP

`classical_graph_nlp.py`

Each sentence is represented as a token graph. Tokens are nodes initialized with GloVe embeddings.

A classical Graph Transformer-style layer computes query, key, and value representations, scaled dot-product attention, message aggregation, and residual node updates. Global mean pooling produces a sentence-level representation before classification.

### Quantum Graph NLP

`quantum_graph_nlp.py`

This model uses the same token-graph representation but replaces the classical query and key transformations with parameterized quantum circuits.

Quantum query and key features are combined with a classical value projection to compute attention scores. The updated graph is globally mean-pooled and passed to a classical classification layer.

### Three-Qubit Pilot

`3-qubit_pilot_implementation.py`

This script demonstrates the basic quantum NLP pipeline on an 8-dimensional sentence representation using three qubits.

It includes:

- GloVe sentence representation
- dimensionality reduction from 50D to 8D
- amplitude encoding
- parameterized quantum rotations
- CNOT entanglement
- Quantum Fourier Transform
- quantum measurement
- three-class classification

The pilot is intended to illustrate how a classical text representation can be mapped into and processed by a quantum circuit.

## Datasets

The repository contains four dataset sizes:

- `event_dataset_50.csv`
- `event_dataset_100.csv`
- `event_dataset_200.csv`
- `event_dataset_500.csv`

Each dataset contains sentences assigned to one of the three event classes.

The scripts use a stratified 80/20 train-test split with random seed 42.

## Text Representation

The models use pretrained GloVe 6B 50-dimensional word embeddings.

Download the following file separately:

```text
glove.6B.50d.txt
```

Place it in the project directory before running the experiments.

The GloVe file is not included in this repository because of its large file size.

## Dimensionality Reduction

Experiments are performed with:

```text
50D -> 50D
50D -> 16D
50D -> 8D
50D -> 4D
```

A fixed random projection is used for the reduced representations so that the same transformation can be reproduced using the configured random seed.

## Quantum Encoding

The quantum models use amplitude encoding.

The required number of qubits is determined by the size of the encoded vector:

| Input Dimension | Padded Dimension | Qubits |
|---:|---:|---:|
| 50 | 64 | 6 |
| 16 | 16 | 4 |
| 8 | 8 | 3 |
| 4 | 4 | 2 |

## Evaluation Metrics

The experiments report:

- Training Accuracy
- Test Accuracy
- Precision
- Recall
- F1 Score
- Loss
- Classification Report

Precision, recall, and F1 are calculated using macro averaging across the three classes.

## Requirements

The main Python packages used by the project are:

```text
numpy
torch
scikit-learn
pennylane
```

A Python virtual environment is recommended.

Example:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install numpy torch scikit-learn pennylane
```

## Running the Experiments

Run the scripts from the project directory.

### Classical Vector

```bash
python classical_vector_nlp.py event_dataset_50.csv
```

### Quantum Vector

```bash
python quantum_vector_nlp.py event_dataset_50.csv
```

### Classical Graph

```bash
python classical_graph_nlp.py event_dataset_50.csv
```

### Quantum Graph

```bash
python quantum_graph_nlp.py event_dataset_50.csv
```

The dataset filename can be replaced with the 100, 200, or 500 sentence dataset.

For example:

```bash
python classical_vector_nlp.py event_dataset_500.csv
```

## Reproducibility

The experiments use a fixed random seed:

```text
SEED = 42
```

This is used for the train-test split, model initialization, and dimensionality-reduction procedure where applicable.

## Research Goal

The project investigates how reducing the dimensionality of classical text representations affects the performance and resource requirements of classical and quantum NLP classification models, and how this relationship changes as the amount of available data increases.

The experiments compare:

- classical vs. quantum processing
- vector vs. graph representations
- different representation dimensions
- different dataset sizes

## Future Work

Possible extensions include:

- experiments with larger datasets
- evaluation across multiple random seeds
- statistical significance testing
- repeated training with a fixed test set
- further optimization of quantum circuits
- experiments on quantum hardware or alternative simulators
