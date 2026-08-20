from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
import csv
import argparse

SEED = 42
EMBEDDING_DIM = 50
REDUCED_DIMENSIONS = (50, 16, 8, 4)
NUMBER_OF_CLASSES = 3
NUMBER_OF_EPOCHS = 150
LEARNING_RATE = 0.01
TEST_SIZE = 0.20


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()

LABEL_NAMES = {
    0: "Military Conflict",
    1: "Diplomatic Event",
    2: "Economic Sanction",
}


def load_dataset(csv_path: str | Path) -> tuple[list[str], np.ndarray]:
    sentences = []
    labels = []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"sentence", "label"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "CSV must contain at least these columns: sentence, label"
            )

        for row in reader:
            sentence = row["sentence"].strip()
            label = int(row["label"])

            if label not in LABEL_NAMES:
                raise ValueError(f"Unexpected class label: {label}")

            sentences.append(sentence)
            labels.append(label)

    if not sentences:
        raise ValueError("Dataset is empty.")

    return sentences, np.asarray(labels, dtype=np.int64)


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def tokenize(sentence: str) -> list[str]:
    return TOKEN_PATTERN.findall(sentence.lower())


def collect_vocabulary(sentences: Iterable[str]) -> set[str]:
    vocabulary = set()
    for sentence in sentences:
        vocabulary.update(tokenize(sentence))
    return vocabulary


def load_glove_embeddings(
        glove_path: str | Path,
        required_words: Iterable[str],
        embedding_dim: int = EMBEDDING_DIM,
) -> dict[str, np.ndarray]:
    required_words = set(required_words)
    embeddings = {}
    glove_path = Path(glove_path)

    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file was not found: {glove_path}\n"
            "Place glove.6B.50d.txt in the same folder as this script."
        )

    with glove_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip().split()

            if len(parts) != embedding_dim + 1:
                continue

            word = parts[0]

            if word not in required_words:
                continue

            embeddings[word] = np.asarray(parts[1:], dtype=np.float64)

            if len(embeddings) == len(required_words):
                break

    return embeddings


def sentence_to_embedding(
        sentence: str,
        embeddings: dict[str, np.ndarray],
        embedding_dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    vectors = [
        embeddings[token]
        for token in tokenize(sentence)
        if token in embeddings
    ]

    if not vectors:
        raise ValueError(
            f"No GloVe words were found for sentence: {sentence!r}"
        )

    sentence_vector = np.mean(vectors, axis=0)

    if sentence_vector.shape != (embedding_dim,):
        raise ValueError(
            f"Expected ({embedding_dim},), received {sentence_vector.shape}."
        )

    return sentence_vector


def encode_sentences(
        sentences: Iterable[str],
        embeddings: dict[str, np.ndarray],
) -> np.ndarray:
    return np.vstack(
        [sentence_to_embedding(sentence, embeddings) for sentence in sentences]
    )


@dataclass
class FixedRandomProjector:
    input_dim: int
    output_dim: int
    seed: int = SEED

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + self.output_dim)
        self.projection_matrix = rng.normal(
            loc=0.0,
            scale=1.0 / math.sqrt(self.output_dim),
            size=(self.input_dim, self.output_dim),
        )

    def transform(self, inputs: np.ndarray) -> np.ndarray:
        return inputs @ self.projection_matrix


def l2_normalize_rows(
        inputs: np.ndarray,
        epsilon: float = 1e-12,
) -> np.ndarray:
    norms = np.linalg.norm(inputs, axis=1, keepdims=True)

    if np.any(norms < epsilon):
        raise ValueError("At least one sentence vector has near-zero norm.")

    return inputs / norms


def prepare_dimension(
        x_train_50: np.ndarray,
        x_test_50: np.ndarray,
        reduced_dimension: int,
) -> tuple[np.ndarray, np.ndarray]:
    if reduced_dimension == EMBEDDING_DIM:
        x_train = x_train_50.copy()
        x_test = x_test_50.copy()
    else:
        projector = FixedRandomProjector(
            input_dim=EMBEDDING_DIM,
            output_dim=reduced_dimension,
            seed=SEED,
        )
        x_train = projector.transform(x_train_50)
        x_test = projector.transform(x_test_50)

    return l2_normalize_rows(x_train), l2_normalize_rows(x_test)


class ClassicalEventClassifier(nn.Module):
    def __init__(
            self,
            input_dim: int,
            number_of_classes: int = NUMBER_OF_CLASSES,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.ReLU(),
            nn.Linear(
                input_dim,
                number_of_classes,
                dtype=torch.float64,
            ),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


@dataclass
class ClassicalResult:
    dimension: int
    train_accuracy: float
    test_accuracy: float
    precision: float
    recall: float
    f1: float
    final_loss: float
    predictions: np.ndarray
    report: str


def train_classical_model(
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        number_of_epochs: int = NUMBER_OF_EPOCHS,
        learning_rate: float = LEARNING_RATE,
        verbose: bool = True,
) -> ClassicalResult:
    input_dim = x_train.shape[1]
    model = ClassicalEventClassifier(input_dim=input_dim)

    x_train_tensor = torch.as_tensor(x_train, dtype=torch.float64)
    y_train_tensor = torch.as_tensor(y_train, dtype=torch.long)
    x_test_tensor = torch.as_tensor(x_test, dtype=torch.float64)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())

    for epoch in range(number_of_epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(x_train_tensor)
        loss = criterion(logits, y_train_tensor)

        loss.backward()
        optimizer.step()

        current_loss = float(loss.item())

        if current_loss < best_loss:
            best_loss = current_loss
            best_model_state = copy.deepcopy(model.state_dict())

        if verbose and (
                epoch == 0
                or (epoch + 1) % 25 == 0
                or epoch + 1 == number_of_epochs
        ):
            with torch.no_grad():
                train_predictions = torch.argmax(logits, dim=1)
                train_accuracy = (
                    (train_predictions == y_train_tensor)
                    .double()
                    .mean()
                    .item()
                )

            print(
                f"dimension={input_dim:2d} | "
                f"epoch={epoch + 1:3d} | "
                f"loss={current_loss:.6f} | "
                f"training_accuracy={train_accuracy:.3f}"
            )

    model.load_state_dict(best_model_state)
    model.eval()

    with torch.no_grad():
        train_predictions = torch.argmax(model(x_train_tensor), dim=1)
        test_predictions = torch.argmax(model(x_test_tensor), dim=1)

    train_predictions_array = train_predictions.cpu().numpy()
    test_predictions_array = test_predictions.cpu().numpy()

    train_accuracy = accuracy_score(y_train, train_predictions_array)
    test_accuracy = accuracy_score(y_test, test_predictions_array)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        test_predictions_array,
        average="macro",
        zero_division=0,
    )

    return ClassicalResult(
        dimension=input_dim,
        train_accuracy=float(train_accuracy),
        test_accuracy=float(test_accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        final_loss=best_loss,
        predictions=test_predictions_array,
        report=classification_report(
            y_test,
            test_predictions_array,
            labels=[0, 1, 2],
            target_names=[
                LABEL_NAMES[0],
                LABEL_NAMES[1],
                LABEL_NAMES[2],
            ],
            zero_division=0,
        ),
    )


def print_classical_summary(results: list[ClassicalResult]) -> None:
    print("\n" + "=" * 96)
    print("CLASSICAL NLP RESULTS")
    print("=" * 96)

    header = (
        f"{'Dimension':>10} "
        f"{'Train Acc':>12} "
        f"{'Test Acc':>12} "
        f"{'Precision':>12} "
        f"{'Recall':>12} "
        f"{'F1':>12} "
        f"{'Loss':>12}"
    )

    print(header)
    print("-" * len(header))

    for result in results:
        print(
            f"{result.dimension:>10} "
            f"{result.train_accuracy:>12.3f} "
            f"{result.test_accuracy:>12.3f} "
            f"{result.precision:>12.3f} "
            f"{result.recall:>12.3f} "
            f"{result.f1:>12.3f} "
            f"{result.final_loss:>12.6f}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate the classical NLP classifier on any CSV dataset "
            "containing sentence,label columns."
        )
    )

    parser.add_argument(
        "dataset",
        type=str,
        help="Path to the CSV dataset, for example event_dataset_100.csv",
    )

    parser.add_argument(
        "--glove",
        type=str,
        default="glove.6B.50d.txt",
        help="Path to glove.6B.50d.txt (default: same folder / current path)",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Fraction of data used for testing (default: 0.20)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset_path = Path(args.dataset).resolve()
    glove_path = Path(args.glove).resolve()

    print(f"Dataset: {dataset_path}")
    print(f"GloVe:   {glove_path}")

    all_sentences, all_labels = load_dataset(dataset_path)

    print(f"\nTotal sentences: {len(all_sentences)}")

    train_sentences, test_sentences, train_labels, test_labels = train_test_split(
        all_sentences,
        all_labels,
        test_size=args.test_size,
        random_state=SEED,
        stratify=all_labels,
    )

    print(f"Training sentences: {len(train_sentences)}")
    print(f"Testing sentences:  {len(test_sentences)}")

    vocabulary = collect_vocabulary(all_sentences)

    embeddings = load_glove_embeddings(
        glove_path=glove_path,
        required_words=vocabulary,
    )

    missing_words = sorted(vocabulary - set(embeddings))
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Loaded GloVe vectors: {len(embeddings)}")
    print(f"Missing GloVe words: {missing_words}")

    x_train_50 = encode_sentences(train_sentences, embeddings)
    x_test_50 = encode_sentences(test_sentences, embeddings)

    results = []

    for reduced_dimension in REDUCED_DIMENSIONS:
        print("\n" + "=" * 84)
        print(f"RUNNING CLASSICAL 50 -> {reduced_dimension}")
        print("=" * 84)

        x_train, x_test = prepare_dimension(
            x_train_50,
            x_test_50,
            reduced_dimension,
        )

        set_seed(SEED)

        result = train_classical_model(
            x_train=x_train,
            y_train=train_labels,
            x_test=x_test,
            y_test=test_labels,
        )

        results.append(result)

        print("\nClassification report:")
        print(result.report)

    print_classical_summary(results)


if __name__ == "__main__":
    main()
