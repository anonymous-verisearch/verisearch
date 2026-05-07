# VeriSearch Anonymous Repository

This repository contains the code and processed data used for anonymous review.

## Structure

- `code/`: implementation files for retrieval, agent execution, noise mapping, and evaluation utilities.
- `data/`: processed noise tables and query-to-document mappings for the supported datasets.
- `requirements.txt`: Python package requirements.

## Setup

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

The main experiment entry is:
```bash
python code/run_experiment.py
```

## Notes

The repository is prepared for anonymous review. Local machine metadata, debug logs, cache files, and personal identifiers have been removed.

