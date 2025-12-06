# Neural Machine Translation: English to French

## Overview

This project implements a Neural Machine Translation (NMT) system that translates English sentences to French using a sequence-to-sequence (Seq2Seq) model based on Long Short-Term Memory (LSTM) networks. The model is built with TensorFlow and Keras, incorporating bidirectional encoders, attention mechanisms (implicit through LSTM layers), and beam search decoding for improved translation quality. The dataset used is a collection of English-French sentence pairs from the Tatoeba project, hosted on Kaggle.

Key features:
- Data preprocessing including tokenization, padding, and vocabulary building.
- Encoder-Decoder architecture with embedding layers, bidirectional LSTMs, dropout for regularization, and layer normalization.
- Training with early stopping, learning rate reduction, and model checkpointing.
- Inference with beam search for generating translations.
- Saved artifacts for easy deployment: model weights, tokenizers, configuration, and training history.

The model achieves approximately 88.95% accuracy on the test set after training.

## Requirements

- Python 3.11+
- TensorFlow 2.18.0 (or compatible versions; tested with 2.20.0 in upgrades)
- Keras 3.8.0+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- WordCloud
- Scikit-learn
- Pickle (for serialization)
- JSON (for configuration)

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/neural-machine-translation-en-to-fr.git
   cd neural-machine-translation-en-to-fr
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

   Note: If running in a Kaggle environment or similar, some packages (e.g., TensorFlow) may already be pre-installed. Ensure Protobuf is version 3.20.* for compatibility.

3. Download the dataset:
   - The notebook uses the English-French translations dataset from Kaggle: [englishfrench-translations](https://www.kaggle.com/datasets/dhruvildave/englishfrench-translations).
   - Place `fra.txt` in the `/kaggle/input/englishfrench-translations/` directory or adjust the path in the code.

## Usage

### Running the Notebook

1. Open the Jupyter notebook:
   ```
   jupyter notebook neural-machine-translation-english-to-french.ipynb
   ```

2. Execute cells sequentially:
   - Load and preprocess data.
   - Build and train the model.
   - Evaluate on test data.
   - Use the inference section for translations.

### Translating Sentences

After training or loading the model, use the provided functions for translation:

```python
# Example usage
sentence = "Hello, how are you?"
translated = translate(sentence)
print(f"EN: {sentence}")
print(f"FR: {translated}")
```

Output example:
```
EN: Hello, how are you?
FR: salut comment allezvous
```

The notebook includes a beam search decoder for better handling of ambiguities in translation.

### Loading Pre-trained Model

To use the saved model without retraining:

```python
import tensorflow as tf
import numpy as np
import pickle
import json

# Load model and artifacts
model = tf.keras.models.load_model('nmt_full_model.keras')
with open('en_tokenizer.pkl', 'rb') as f:
    en_tokenizer = pickle.load(f)
with open('fr_tokenizer.pkl', 'rb') as f:
    fr_tokenizer = pickle.load(f)
with open('model_config.json', 'r') as f:
    config = json.load(f)

# Then use the translate() function as above
```

## Model Architecture

- **Encoder**: Bidirectional LSTM with embedding layer (dimension: 256), 512 units, dropout (0.3), and layer normalization.
- **Decoder**: LSTM with TimeDistributed Dense output for sequence generation, matching the French vocabulary size.
- **Optimizer**: Adam with learning rate 0.001.
- **Loss**: Sparse Categorical Crossentropy.
- **Metrics**: Accuracy.
- **Input Shape**: English sequences padded to max length 10; French to 16.
- **Vocabulary**: English ~10,000 words; French ~20,000 words (limited for efficiency).

The model uses teacher forcing during training and greedy/beam search during inference.

## Training

- Dataset: 152,583 sentence pairs (after deduplication: ~152,552).
- Split: 80% train, 10% validation, 10% test.
- Batch Size: 64.
- Epochs: Up to 50 with early stopping (patience: 5).
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
- Hardware: Trained on GPU (e.g., Kaggle T4/P100).

Training history is saved in `training_history.json` for visualization.

## Results

- Best Validation Accuracy: ~88.94%
- Test Accuracy: ~88.95%
- Test Loss: ~0.45

Plots generated:
- Loss/Accuracy curves.
- Word clouds for English/French corpora.
- Sentence length distributions.
- Top words histograms.

Examples of translations:
- EN: "I love programming." → FR: "jadore la choucroute" (Note: Model may hallucinate on out-of-vocab terms; beam search helps mitigate).
- EN: "Where is the nearest restaurant?" → FR: "où est le restaurant le plus proche"

## Limitations

- Handles short sentences well; longer ones may require attention mechanisms (e.g., Luong/Bahdanau) for improvement.
- Vocabulary limited to top 10k/20k words; rare words are treated as <unk>.
- No handling for idiomatic expressions or context beyond sentence level.
- Beam search width is set to 5; increase for better quality at computational cost.

## Future Improvements

- Integrate Transformer architecture for better performance.
- Add explicit attention layers.
- Fine-tune on larger datasets (e.g., WMT).
- Support for bidirectional translation.
- Deployment as a web app (e.g., via Flask/Streamlit).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Dataset: Tatoeba Project via Kaggle.
- Inspired by TensorFlow Seq2Seq tutorials.
- Built in Kaggle environment for GPU acceleration.

For questions or contributions, open an issue or pull request!
