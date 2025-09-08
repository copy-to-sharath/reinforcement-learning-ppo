#!/bin/bash

# Create main directories
mkdir -p configs
mkdir -p scripts
mkdir -p src
mkdir -p data
mkdir -p models
mkdir -p logs

# Create subdirectories inside src
mkdir -p src/utils

# Create empty placeholder files
touch configs/config.py
touch scripts/train.py
touch scripts/compare.py
touch src/__init__.py
touch src/callbacks.py
touch src/environment.py
touch src/rssm.py
touch src/dreamer_agent.py
touch src/utils/quantization.py

echo "Project structure created successfully!"
echo "Please place your data files in the 'data' directory."