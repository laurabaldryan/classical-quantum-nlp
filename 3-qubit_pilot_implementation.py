import math
import random
import re
import copy

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

SEED = 42

EMBEDDING_DIM = 50
REDUCED_DIM = 8

NUMBER_OF_QUBITS = 3
NUMBER_OF_CLASSES = 3
NUMBER_OF_LAYERS = 2

NUMBER_OF_EPOCHS = 150
LEARNING_RATE = 0.03


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()

sentences = [

    "Russia launched missile strikes near Kyiv",
    "Ukraine reported heavy fighting in the eastern region",
    "Troops advanced near the border",
    "The army attacked several military targets",

    "The presidents met to discuss a peace agreement",
    "Diplomats held negotiations at the United Nations",
    "Officials signed a diplomatic cooperation agreement",
    "Leaders attended international peace talks",

    "The EU announced new sanctions against Russia",
    "The government imposed economic sanctions",
    "New trade restrictions were introduced",
    "Officials announced financial penalties against the country",
]

labels = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1,
    2, 2, 2, 2,
])

LABEL_NAMES = {
    0: "Military Conflict",
    1: "Diplomatic Event",
    2: "Economic Sanction",
}

TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def tokenize(sentence):
    return TOKEN_PATTERN.findall(sentence.lower())


def collect_vocabulary(sentences):
    vocabulary = set()

    for sentence in sentences:
        vocabulary.update(tokenize(sentence))

    return vocabulary


def load_glove_embeddings(
        glove_path,
        required_words,
        embedding_dim=50,
):
    required_words = set(required_words)
    embeddings = {}

    with open(glove_path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.rstrip().split()

            if len(parts) != embedding_dim + 1:
                continue

            word = parts[0]

            if word not in required_words:
                continue

            embeddings[word] = np.asarray(
                parts[1:],
                dtype=np.float64,
            )

            if len(embeddings) == len(required_words):
                break

    return embeddings


def sentence_to_embedding(sentence, embeddings):
    word_vectors = [

        embeddings[token]

        for token in tokenize(sentence)

        if token in embeddings
    ]

    if not word_vectors:
        raise ValueError(
            f"No GloVe words found for sentence: {sentence}"
        )

    sentence_vector = np.mean(
        word_vectors,
        axis=0,
    )

    return sentence_vector


def encode_sentences(sentences, embeddings):
    return np.vstack([

        sentence_to_embedding(
            sentence,
            embeddings,
        )

        for sentence in sentences
    ])


def create_projection_matrix():
    rng = np.random.default_rng(
        SEED + REDUCED_DIM
    )

    projection_matrix = rng.normal(

        loc=0.0,

        scale=1.0 / math.sqrt(REDUCED_DIM),

        size=(
            EMBEDDING_DIM,
            REDUCED_DIM,
        ),
    )

    return projection_matrix


def reduce_to_8_dimensions(
        x_train_50,
        x_test_50,
):
    projection_matrix = create_projection_matrix()

    x_train_8 = (
            x_train_50 @ projection_matrix
    )

    x_test_8 = (
            x_test_50 @ projection_matrix
    )

    return x_train_8, x_test_8


def normalize_rows(x):
    norms = np.linalg.norm(
        x,
        axis=1,
        keepdims=True,
    )

    return x / norms


device = qml.device(
    "default.qubit",
    wires=NUMBER_OF_QUBITS,
)


def ring_cnot():
    qml.CNOT(wires=[0, 1])

    qml.CNOT(wires=[1, 2])

    qml.CNOT(wires=[2, 0])


def trainable_layer(weights):
    for qubit in range(NUMBER_OF_QUBITS):
        qml.RX(
            weights[qubit, 0],
            wires=qubit,
        )

        qml.RY(
            weights[qubit, 1],
            wires=qubit,
        )

        qml.RZ(
            weights[qubit, 2],
            wires=qubit,
        )

    ring_cnot()

    for qubit in range(NUMBER_OF_QUBITS):
        qml.RY(
            weights[qubit, 3],
            wires=qubit,
        )

    qml.QFT(
        wires=range(NUMBER_OF_QUBITS)
    )


@qml.qnode(
    device,
    interface="torch",
    diff_method="backprop",
)
def quantum_circuit(
        inputs,
        weights,
):
    qml.AmplitudeEmbedding(
        features=inputs,
        wires=range(NUMBER_OF_QUBITS),
        normalize=True,
    )

    for layer in range(NUMBER_OF_LAYERS):
        trainable_layer(
            weights[layer]
        )

    return tuple(

        qml.expval(
            qml.PauliX(qubit)
        )

        for qubit in range(
            NUMBER_OF_QUBITS
        )
    )


class QuantumClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum_weights = nn.Parameter(

            0.01 * torch.randn(

                NUMBER_OF_LAYERS,
                NUMBER_OF_QUBITS,
                4,

                dtype=torch.float64,
            )
        )

        self.output_layer = nn.Linear(
            NUMBER_OF_QUBITS,
            NUMBER_OF_CLASSES,
            dtype=torch.float64,
        )

    def forward(self, inputs):
        outputs = []

        for sentence_vector in inputs:
            measurements = quantum_circuit(
                sentence_vector,
                self.quantum_weights,
            )

            measurements = torch.stack(
                measurements
            )

            outputs.append(
                measurements
            )

        quantum_features = torch.stack(
            outputs
        )

        logits = self.output_layer(
            quantum_features
        )

        return logits


print("\n")
print("THREE-QUBIT QUANTUM NLP PILOT EXPERIMENT")
print("\n")

print("\nTotal sentences:", len(sentences))
print("Original dimension:", EMBEDDING_DIM)
print("Reduced dimension:", REDUCED_DIM)
print("Number of qubits:", NUMBER_OF_QUBITS)

train_sentences, test_sentences, y_train, y_test = (
    train_test_split(

        sentences,
        labels,

        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )
)

print("\nTraining sentences:", len(train_sentences))
print("Testing sentences:", len(test_sentences))

vocabulary = collect_vocabulary(sentences)

embeddings = load_glove_embeddings(
    "glove.6B.50d.txt",
    vocabulary,
)

print("\nVocabulary size:", len(vocabulary))
print("Loaded GloVe vectors:", len(embeddings))

x_train_50 = encode_sentences(
    train_sentences,
    embeddings,
)

x_test_50 = encode_sentences(
    test_sentences,
    embeddings,
)

print("\nOriginal training shape:")
print(x_train_50.shape)

x_train_8, x_test_8 = reduce_to_8_dimensions(
    x_train_50,
    x_test_50,
)

x_train_8 = normalize_rows(x_train_8)
x_test_8 = normalize_rows(x_test_8)

print("\nAfter dimensionality reduction:")
print("Train shape:", x_train_8.shape)
print("Test shape:", x_test_8.shape)

print("\n")
print("EXAMPLE 8D SENTENCE VECTOR")
print("\n")

print("\nSentence:")
print(train_sentences[0])

print("\nNormalized 8D vector:")

for i, value in enumerate(x_train_8[0]):
    print(f"x{i} = {value:.6f}")

basis_states = [
    "|000>",
    "|001>",
    "|010>",
    "|011>",
    "|100>",
    "|101>",
    "|110>",
    "|111>",
]

print("\nAmplitude mapping:")

for state, value in zip(
        basis_states,
        x_train_8[0]
):
    print(
        f"{state} -> {value:.6f}"
    )

x_train_tensor = torch.tensor(
    x_train_8,
    dtype=torch.float64,
)

x_test_tensor = torch.tensor(
    x_test_8,
    dtype=torch.float64,
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long,
)

set_seed()

model = QuantumClassifier()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

best_loss = float("inf")
best_state = copy.deepcopy(
    model.state_dict()
)

print("\n")
print("TRAINING")
print("\n")

for epoch in range(NUMBER_OF_EPOCHS):

    model.train()

    optimizer.zero_grad()

    logits = model(
        x_train_tensor
    )

    loss = criterion(
        logits,
        y_train_tensor,
    )

    loss.backward()

    optimizer.step()

    current_loss = loss.item()

    if current_loss < best_loss:
        best_loss = current_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

    if (
            epoch == 0
            or (epoch + 1) % 25 == 0
            or epoch + 1 == NUMBER_OF_EPOCHS
    ):
        predictions = torch.argmax(
            logits,
            dim=1,
        )

        accuracy = (
                predictions
                == y_train_tensor
        ).double().mean().item()

        print(
            f"Epoch {epoch + 1:3d} | "
            f"Loss = {current_loss:.6f} | "
            f"Train accuracy = {accuracy:.3f}"
        )

model.load_state_dict(
    best_state
)

model.eval()

with torch.no_grad():
    train_logits = model(
        x_train_tensor
    )

    test_logits = model(
        x_test_tensor
    )

    train_predictions = torch.argmax(
        train_logits,
        dim=1,
    )

    test_predictions = torch.argmax(
        test_logits,
        dim=1,
    )

train_predictions = (
    train_predictions.numpy()
)

test_predictions = (
    test_predictions.numpy()
)

train_accuracy = accuracy_score(
    y_train,
    train_predictions,
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions,
)

precision, recall, f1, _ = (
    precision_recall_fscore_support(

        y_test,
        test_predictions,

        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )
)

print("\n")
print("FINAL THREE-QUBIT RESULTS")
print("\n")

print(
    f"Dimension:       8"
)

print(
    f"Number qubits:   3"
)

print(
    f"Train accuracy:  {train_accuracy:.3f}"
)

print(
    f"Test accuracy:   {test_accuracy:.3f}"
)

print(
    f"Precision:       {precision:.3f}"
)

print(
    f"Recall:          {recall:.3f}"
)

print(
    f"F1 score:        {f1:.3f}"
)

print(
    f"Best loss:       {best_loss:.6f}"
)

print("\nClassification report:")

print(
    classification_report(

        y_test,
        test_predictions,

        labels=[0, 1, 2],

        target_names=[
            "Military Conflict",
            "Diplomatic Event",
            "Economic Sanction",
        ],

        zero_division=0,
    )
)

print("\n")
print("Test sentence predictions")
print("\n")

for sentence, actual, predicted in zip(
        test_sentences,
        y_test,
        test_predictions,
):
    print("\nSentence:")
    print(sentence)

    print(
        "Actual:",
        LABEL_NAMES[actual]
    )

    print(
        "Predicted:",
        LABEL_NAMES[predicted]
    )