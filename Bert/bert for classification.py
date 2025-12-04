from transformers import (
    BertTokenizer, BertModel,
    TrainingArguments, Trainer, BertForSequenceClassification,
    PreTrainedModel, BertConfig
)
from datasets import load_dataset, ClassLabel
from transformers.modeling_outputs import SequenceClassifierOutput
import torch
import torch.nn as nn
import os

#====================================================
# Device setup
#====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

#====================================================
# Load and prepare dataset
#====================================================
# Load the "emotion" dataset from HuggingFace
dataset = load_dataset("emotion", split="train", cache_dir="./hf_cache")

# Keep only labels 0 (sadness), 1 (joy), and 3 (anger)
dataset = dataset.filter(lambda x: x["label"] in [0, 1, 3])

# Remap labels: 0→0, 1→1, 3→2
label_map = {0: 0, 1: 1, 3: 2}
dataset = dataset.map(lambda x: {"label": label_map[x["label"]]})

# Update dataset labels to proper ClassLabel format
new_label_feature = ClassLabel(num_classes=3, names=["sadness", "joy", "anger"])
dataset = dataset.cast_column("label", new_label_feature)

# Split into train/test (80/20)
dataset = dataset.train_test_split(test_size=0.2)

#====================================================
# Tokenization
#====================================================
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", cache_dir="./hf_cache")

# Tokenize function (padded/truncated)
def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

# Apply tokenization
dataset = dataset.map(tokenize, batched=True)

# Keep only the tensors needed by the model
dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

#====================================================
# TrainingArguments (hyperparameters)
#====================================================
train_args = TrainingArguments(
    output_dir="./results",         # Folder to save checkpoints
    overwrite_output_dir=True,      # Overwrite old outputs
    num_train_epochs=1,             # Set to small number for demo
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,             # Standard for BERT
    weight_decay=0.01,
    save_strategy="epoch",          # Save model every epoch
    eval_strategy="epoch",          # Evaluate every epoch
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,        # Lower loss = better
    fp16=True,                      # Mixed precision for speed
    report_to="none"
)

os.environ["WANDB_DISABLED"] = "true"   # Disable W&B logging

#====================================================
# Fine-tuning full BERT (baseline model)
#====================================================
model_full = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3,
    cache_dir="./hf_cache"
)

trainer_full = Trainer(
    model=model_full,
    args=train_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

print("Training FULL BERT...")
trainer_full.train()

#====================================================
# Custom model: freeze all layers except last 2 encoder layers + pooler
#====================================================
class BertMultiClassClassifier(PreTrainedModel):
    """Custom BERT classifier where only last 2 layers + pooler + classifier are trainable."""

    def __init__(self, config):
        super().__init__(config)

        # Load base BERT model
        self.bert = BertModel.from_pretrained("bert-base-uncased")

        # Classification head
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        # Freeze all layers
        for param in self.bert.parameters():
            param.requires_grad = False

        # Unfreeze last 2 encoder layers
        for layer in self.bert.encoder.layer[-2:]:
            for param in layer.parameters():
                param.requires_grad = True

        # Unfreeze BERT pooler (final dense layer)
        for param in self.bert.pooler.parameters():
            param.requires_grad = True

        # Classifier must be trainable
        for param in self.classifier.parameters():
            param.requires_grad = True

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        # Pass inputs through BERT encoder
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use pooled output (CLS token embedding)
        pooled_output = outputs.pooler_output

        # Compute logits (unnormalized scores)
        logits = self.classifier(pooled_output)

        # Compute cross-entropy loss if labels provided
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        # Return in HF format
        return SequenceClassifierOutput(loss=loss, logits=logits)


# Load config with correct number of labels
config = BertConfig.from_pretrained("bert-base-uncased", num_labels=3)

# Instantiate frozen-layer model
model_freeze = BertMultiClassClassifier(config).to(device)

# Trainer object
trainer_freeze = Trainer(
    model=model_freeze,
    args=train_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)

print("Training FREEZE MODEL...")
trainer_freeze.train()

#====================================================
# Prediction function for inference
#====================================================
label_names = ["sadness", "joy", "anger"]
device = next(model_freeze.parameters()).device

def predict_text(text, model, tokenizer):
    """Perform inference on a single text input."""
    
    # Convert text → tensors
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    # Remove token_type_ids if model doesn't use them
    inputs.pop("token_type_ids", None)

    # Move to GPU/CPU
    inputs = {k: v.to(device) for k, v in inputs.items()}

    model.eval()
    with torch.no_grad():
        logits = model(**inputs).logits

        # Predicted class index
        pred = torch.argmax(logits, dim=1).item()

        # Confidence score using softmax
        conf = torch.softmax(logits, dim=1)[0][pred].item()

    # Print results
    print(f"\nText: {text}")
    print(f"Predicted label: {label_names[pred]} (confidence: {conf:.2f})")
    
    return label_names[pred], conf


# Test the model
predict_text("i have an exam but i need to be ready", model_freeze, tokenizer)
