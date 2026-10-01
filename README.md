# Inverse SimFOL

Official implementation of the paper **How Can Similarity Be Explained?
Modeling Multiple Points of View with
Inverse simFOL** accepted at COMMA 2026.

Paper: [How Can Similarity Be Explained? Modeling Multiple Points of View with Inverse simFOL](https://hal.science/hal-05754054v1)

# Cite us

If you use this repository in your research, please cite our paper:

```bibtex
@inproceedings{pireaud:hal-05754054,
  TITLE = {{How Can Similarity Be Explained? Modeling Multiple Points of View with Inverse simFOL}},
  AUTHOR = {Pireaud, Nino and David, Victor and Monnin, Pierre and Cabrio, Elena and Villata, Serena and Hunter, Anthony},
  URL = {https://hal.science/hal-05754054},
  BOOKTITLE = {{COMMA}},
  ADDRESS = {Barcelone, Spain},
  PUBLISHER = {{IOS Press}},
  SERIES = {Frontiers in Artificial Intelligence and Applications},
  YEAR = {2026},
  MONTH = Sep,
  DOI = {10.3233/faia260800},
  KEYWORDS = {Argumentation ; Text-to-Logic ; Explainable Similarity},
  PDF = {https://hal.science/hal-05754054v1/file/FAIA-428-FAIA260800.pdf},
  HAL_ID = {hal-05754054},
  HAL_VERSION = {v1},
}
```


# Installation

### Clone the repository

```bash
git clone https://github.com/N1N0-P/Inverse-simFOL.git
cd Inverse-simFOL
```

### Install dependencies

The repository was developed and tested using **Python 3.12.4**.

Some experiments were developed using the CUDA 11.8 version of PyTorch. Install the corresponding PyTorch wheels first:

```bash
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

# Repository Structure

The project is organized into two main components:

### `inverse simFOL/`

This module implements a genetic algorithm designed to search for candidate solutions (i.e., weight vectors) that allow the SimFOL framework to explain the similarity between two inputs.

In `main.py`, set the `MODE` variable to either `"sentence"` or `"argument"` depending on the type of objects you want to run the algorithm on. 

---

### `Results_analysis/`

This module contains scripts for analyzing the results produced by the genetic algorithm.

It:
1) Applies the coherence filter on all solutions.
2) Compares the statistics resulting from hierarchical classification applied on solutions with and without the coherence filter.
3) Produces the same statistics on the FOL pairs for which no solution is retained after the coherence filter.

---
# Acknowledgements

This work was supported by the French National Research Agency (ANR) grant AGGREEY ANR-22-CE23-0005, and by the French government, through the 3IA Cote
d’Azur Investments in the project managed by ANR-23-IACL-0001.