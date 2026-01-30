#!/usr/bin/env python3
"""
Advanced training script entry point for 99%+ accuracy.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train_advanced import main

if __name__ == '__main__':
    main()
