# fnopy

`fnopy` is a Python package for applying **Fourier Neural Operators (FNOs)** to predict **2D flow fields** in computational fluid dynamics (CFD) problems.  
The package enables rapid surrogate modeling by learning flow solutions directly from boundary conditions and geometry parameters, significantly reducing the need for expensive CFD simulations.

## Overview

Traditional CFD simulations can be computationally intensive, especially when exploring large design spaces or running optimization loops.  
`fnopy` leverages **Fourier Neural Operators (FNOs)** — a neural architecture designed to learn mappings between function spaces — to approximate CFD solutions efficiently.  

With `fnopy`, users can predict full 2D flow fields given:
- An **inlet 2D flow field**  
- **Geometry parameters** describing the domain  
- A **mass flow boundary condition**

This makes it useful for design exploration, control, and optimization in fluid mechanics.

## Features

- Train and evaluate Fourier Neural Operator models on flow data  
- Predict 2D flow fields directly from boundary conditions and geometry inputs  
- Support for parameterized geometries and mass flow variations  
- Utilities for dataset preprocessing and loading  
- Modular training pipeline with reproducibility in mind  

## Installation

Clone the repository and install locally:

```bash
git clone https://github.com/jhell1717/fnopy.git
cd fnopy
pip install -e .
