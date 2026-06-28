# Image Similarity & Duplicate Detector

A lightweight, robust Python toolkit designed to identify, compare, and clean up datasets of images by detecting duplicates and near-duplicates using perceptual hashing and feature extraction techniques.

## Features
- **Perceptual Hashing (pHash):** Fast and reliable detection of near-duplicate images, invariant to minor resizing or compression.
- **Comparison Modes:** Choose between different algorithms based on your precision needs:
    - *Basic:* Quick pHash/dHash for massive dataset cleaning.
    - *Advanced:* Feature-based matching (ORB) for detecting crops and rotations.
- **Configurable Thresholds:** Easily adjust sensitivity to define what constitutes a "match" for your specific use case.

## Getting Started

### Prerequisites
You will need Python 3.x installed. Install the required dependencies:

```bash
pip install Pillow imagehash opencv-python