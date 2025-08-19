# NanoGPT TinyStories Fine-Tuning

This project demonstrates how to fine-tune and evaluate a lightweight GPT model (NanoGPT) on the TinyStories dataset using PyTorch. The workflow includes data preprocessing, model configuration, training, evaluation, and inference, with experiment tracking via Weights & Biases (wandb).

## Features
- **NanoGPT Training Pipeline**: End-to-end pipeline for training a compact GPT model on the TinyStories dataset.
- **Efficient Data Preprocessing**: Uses Hugging Face `datasets` and `tiktoken` for fast tokenization and memory-mapped storage.
- **Custom Model Configuration**: Defines a reduced-parameter GPT architecture for efficient training and inference.
- **Advanced Training Loop**: Implements gradient accumulation, learning rate scheduling, and model checkpointing.
- **Experiment Tracking**: Integrates Weights & Biases (wandb) for real-time logging and visualization.
- **Automated Evaluation and Inference**: Includes scripts for loss visualization and text generation from custom prompts.

## Project Structure
- `nano_1st_iteration.ipynb`: Main Jupyter notebook containing all code for data processing, model training, evaluation, and inference.

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/karpathy/nanoGPT.git
```

### 2. Install Dependencies
```bash
pip install tiktoken wandb datasets
```

### 3. Download and Prepare Data
The notebook automatically downloads and tokenizes the TinyStories dataset using Hugging Face `datasets` and `tiktoken`. Tokenized data is saved as memory-mapped binary files for efficient loading.

### 4. Configure the Model
A custom `GPTConfig` class is defined in the notebook to set model hyperparameters (block size, vocab size, number of layers/heads, embedding size, dropout, etc.).

### 5. Training
- The training loop uses gradient accumulation, learning rate warmup, cosine decay, and mixed-precision (AMP) for efficient training.
- Model checkpoints are saved automatically when validation loss improves.
- Training and validation loss are logged to wandb for real-time monitoring.

### 6. Evaluation and Inference
- Training and validation loss curves are plotted for analysis.
- The best model is loaded for inference, and text is generated from custom prompts.

## Usage
Open `finetuning_nanoGPT.ipynb` in Jupyter or VS Code and run the cells sequentially. You can modify the model configuration, training hyperparameters, or prompts as needed.

## Example Prompts to test the completions
```
Once upon a time
There was a little girl
The brave knight
In a magical forest
```

## Results
- The notebook provides training and validation loss plots.
- Generated text samples demonstrate the model's ability to create short stories based on prompts.

## Experiment Tracking
- All training runs and metrics are logged to [Weights & Biases](https://wandb.ai/).
- You can view experiment dashboards, compare runs, and analyze model performance.

## License
This project is for educational and research purposes. Please refer to the original [NanoGPT repository](https://github.com/karpathy/nanoGPT) for license details.

## Acknowledgements
- [NanoGPT by Andrej Karpathy](https://github.com/karpathy/nanoGPT)
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [Weights & Biases](https://wandb.ai/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets)
- [tiktoken Tokenizer](https://github.com/openai/tiktoken)
