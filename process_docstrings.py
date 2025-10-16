#!/usr/bin/env python3
"""
Script to add type annotations and remove Parameters sections from all lgd_modeling files.
Handles visualization.py and modeling/*.py files.
"""

import re
from pathlib import Path

def process_docstring(content):
    """Remove Parameters section from docstrings."""
    # Pattern to match Parameters section
    pattern = r'(\s+"""\n.*?)\n\s+Parameters\s*\n\s+-+\s*\n(?:.*?\n)*?\s+Returns\s*\n\s+-+\s*\n'
    replacement = r'\1\n    Returns\n    -------\n'
    
    # Try to replace Parameters sections
    result = re.sub(pattern, replacement, content, flags=re.DOTALL)
    
    # If that didn't work, try more aggressive pattern
    if result == content:
        pattern2 = r'(\s+"""\n.*?)\n\s+Parameters\s*\n\s+-+.*?(?=\n\s+(?:Returns|Examples|Raises|Notes|""")'
        replacement2 = r'\1\n    '
        result = re.sub(pattern2, replacement2, content, flags=re.DOTALL)
    
    return result

# List of files to process
files = [
    'lgd_modeling/visualization.py',
    'lgd_modeling/modeling/tobit.py',
    'lgd_modeling/modeling/utils.py',
]

for filepath in files:
    path = Path(filepath)
    if not path.exists():
        print(f"Skipping {filepath} - not found")
        continue
    
    print(f"Processing {filepath}...")
    content = path.read_text()
    
    # Process docstrings
    new_content = process_docstring(content)
    
    # Write back
    path.write_text(new_content)
    print(f"✓ Updated {filepath}")

print("\n✓ All files processed!")
