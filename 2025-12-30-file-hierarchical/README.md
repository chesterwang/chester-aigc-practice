# File Hierarchical Clustering

This script scans a directory, extracts file names, generates embeddings using the Hugging Face Inference API with the BAAI/bge-large-zh-v1.5 model, and performs hierarchical clustering on the file names.

## Features

- Scans a directory recursively to find all files
- Generates embeddings for file names using the Hugging Face Inference API
- Performs hierarchical clustering on the embeddings
- Groups similar file names into clusters (up to 50 clusters)

## Requirements

- Python 3.13+
- Hugging Face Hub
- Scikit-learn
- NumPy
- Requests

## Installation

1. Make sure you have Python 3.13+ installed
2. Install the dependencies using uv:

```bash
uv sync
```

## Usage

```bash
python main.py <directory_path> [options]
```

### Options

- `--model`: Model name for generating embeddings (default: BAAI/bge-large-zh-v1.5)
- `--max-clusters`: Maximum number of clusters (default: 50)
- `--token`: Hugging Face API token (optional, will use HF_TOKEN environment variable if not provided)
- `--include-hidden`: Include hidden files and directories in the scan (default: False)

### Example

```bash
python main.py /path/to/directory
python main.py /path/to/directory --max-clusters 30
python main.py /path/to/directory --model BAAI/bge-large-zh-v1.5
python main.py /path/to/directory --token YOUR_HF_TOKEN
python main.py /path/to/directory --include-hidden
```

## How It Works

1. The script recursively scans the specified directory to find all files
2. It extracts the relative paths of all files
3. It generates embeddings for each file name using the Hugging Face Inference API
4. It performs hierarchical clustering on the embeddings
5. It displays the clustering results, grouping similar file names together

## Hugging Face API Token

To use this script, you may need a Hugging Face API token if the model requires authentication. You can:

1. Get your token from [Hugging Face](https://huggingface.co/settings/tokens)
2. Pass it directly using the `--token` option
3. Or set the `HF_TOKEN` environment variable:

```bash
export HF_TOKEN=your_token_here
python main.py /path/to/directory
```