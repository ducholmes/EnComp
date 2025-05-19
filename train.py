import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from old.model import TextProbNet


def detect_sent_bound(input_ids, tokenizer):
    """
    Helper function to detect sentence boundaries in tokenized text

    Args:
        input_ids: Input IDs tensor from tokenizer
        tokenizer: The tokenizer used

    Returns:
        List of (start, end) tuples for each sentence
    """
    # Convert input_ids to list if it's a tensor
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()

    boundaries = []
    start_idx = 0

    # Get period tokens (different tokenizers might encode these differently)
    period_token_ids = set()
    for punct in [".", "?", "!"]:
        token = tokenizer.encode(punct, add_special_tokens=False)
        if token:
            period_token_ids.add(token[0])

    for i, token_id in enumerate(input_ids):
        # Check for period, question mark, or exclamation mark
        if token_id in period_token_ids:
            # End of sentence found
            if i > start_idx:
                boundaries.append((start_idx, i + 1))
            start_idx = i + 1

    # Add the last sentence if it exists
    if start_idx < len(input_ids):
        boundaries.append((start_idx, len(input_ids)))

    # If no boundaries were found, treat the whole text as one sentence
    if not boundaries:
        boundaries.append((0, len(input_ids)))

    return boundaries


def train_model(
    model, train_dataloader, val_dataloader=None, epochs=3, learning_rate=2e-5
):
    """
    Training function for the model

    Args:
        model: The TextProbabilityPredictor model
        train_dataloader: DataLoader for training data
        val_dataloader: DataLoader for validation data (optional)
        epochs: Number of training epochs
        learning_rate: Learning rate for optimizer

    Returns:
        Trained model
    """
    # First move model to GPU if available (IMPORTANT for Flash Attention 2.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")

    # Set up optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Set up scheduler
    total_steps = len(train_dataloader) * epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_dataloader:
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Detect sentence boundaries
            sentence_boundaries = []
            for ids in input_ids:
                boundaries = detect_sent_bound(ids, model.tokenizer)
                sentence_boundaries.append(boundaries)

            # Forward pass
            optimizer.zero_grad()
            probabilities, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sentence_boundaries=sentence_boundaries,
            )

            # Calculate loss
            loss = F.binary_cross_entropy(probabilities, labels)

            # Backward pass
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch+1}/{epochs}, Training Loss: {avg_train_loss:.4f}")

        # Validation
        if val_dataloader:
            model.eval()
            val_loss = 0
            correct_preds = 0
            total_preds = 0

            with torch.no_grad():
                for batch in val_dataloader:
                    # Move batch to device
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    # Detect sentence boundaries
                    sentence_boundaries = []
                    for ids in input_ids:
                        boundaries = detect_sent_bound(ids, model.tokenizer)
                        sentence_boundaries.append(boundaries)

                    # Forward pass
                    probabilities, _ = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        sentence_boundaries=sentence_boundaries,
                    )

                    # Calculate loss
                    loss = F.binary_cross_entropy(probabilities, labels)
                    val_loss += loss.item()

                    # Calculate accuracy
                    predictions = (probabilities >= 0.5).float()
                    correct_preds += (predictions == labels).sum().item()
                    total_preds += labels.size(0)

            avg_val_loss = val_loss / len(val_dataloader)
            accuracy = correct_preds / total_preds
            print(f"Validation Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.4f}")

    return model


def prepare_data(texts, labels, tokenizer, max_length=512, batch_size=16):
    """
    Prepare data for training

    Args:
        texts: List of text strings
        labels: List of binary labels (0 or 1)
        tokenizer: ModernBERT tokenizer
        max_length: Maximum sequence length
        batch_size: Batch size for training

    Returns:
        DataLoader for training
    """
    from torch.utils.data import Dataset, DataLoader

    class TextDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_length):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            self.labels = torch.tensor(labels, dtype=torch.float)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return {
                "input_ids": self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    # Create dataset
    dataset = TextDataset(texts, labels, tokenizer, max_length)

    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return dataloader


def predict_probability(text, model, tokenizer):
    """
    Function to get probability prediction for a single text

    Args:
        text: Input text string
        model: Trained TextProbabilityPredictor model
        tokenizer: ModernBERT tokenizer

    Returns:
        Probability prediction
    """
    # Ensure model is on the right device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # Tokenize input
    encodings = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    input_ids = encodings["input_ids"].to(device)
    attention_mask = encodings["attention_mask"].to(device)

    # Detect sentence boundaries
    sentence_boundaries = [detect_sent_bound(input_ids[0], tokenizer)]

    # Get prediction
    with torch.no_grad():
        probability, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            sentence_boundaries=sentence_boundaries,
        )

    return probability.item()


def example_usage():
    """
    Example of how to use the model
    """
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")

    # Initialize model (on CPU first)
    model = TextProbNet()
    # Attach tokenizer to model for convenience
    model.tokenizer = tokenizer

    # Count and print the number of parameters.

    # Move model to GPU explicitly BEFORE using it
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Example training data
    train_texts = [
        "This is a positive example that should get a high probability.",
        "This is a negative example that should get a low probability.",
        "The ModernBERT model is effective for various NLP tasks.",
        "Hierarchical attention helps focus on important parts of text.",
    ]
    train_labels = [1.0, 0.0, 1.0, 1.0]

    # Prepare data
    train_dataloader = prepare_data(train_texts, train_labels, tokenizer, batch_size=2)

    # Train model
    model = train_model(model, train_dataloader, epochs=2)

    # Test inference
    test_text = "This is a test example to see if our model works correctly."
    probability = predict_probability(test_text, model, tokenizer)
    print(f"Predicted probability: {probability:.4f}")


if __name__ == "__main__":
    example_usage()
