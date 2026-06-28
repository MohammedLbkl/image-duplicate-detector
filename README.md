# Image Duplicate Finder (DINOv2)

This script detects duplicate or highly similar images in a given directory using PyTorch and DINOv2.

## Installation

Install the necessary dependencies using the provided requirements file:

```bash
pip install -r requirements.txt
```

## Usage

Run the script from the command line by passing the path to the directory containing your images:

```bash
python main.py <path_to_directory>
```

**Example:**

```bash
python main.py data/test-duplicate
```

## Output

- **Console**: Displays the detected hardware (CPU/GPU) and the total execution time.
- **`log.log`**: A log file is generated in the root folder containing all found duplicate pairs sorted by their similarity score.