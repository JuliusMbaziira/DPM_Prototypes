# DPM_Prototypes

This repository contains the verified standalone prototypes referenced in 
**Appendix "Design Deliverables and Prototype Implementations"** of the EngD thesis.

Each prototype explores a specific design decision in the Discrete Particle Method (DPM) solver:
- main_omp.cpp — Shared-memory OpenMP demonstrator for the force–integration loop  
- FC2D_ON1_* and FC3D_ON1_* — Free-cooling 2D/3D testbeds for neighbour search and wall forces  
- FW1_main.cpp / FW2_main.cpp — Identity-based parallelisation following Foster’s methodology  
- DPM.h — Common particle structure and helper routines  
- performance_results_*.txt — Timing artefacts for validation  

### Build instructions
g++ -O2 -std=c++17 -fopenmp <source>.cpp -o <target>

### Example:
g++ -O2 -std=c++17 -fopenmp FC3D_ON1_Walls_Benchmarked.cpp -o fc3d_walls
./fc3d_walls

### Repository contents
See Table (Design Deliverables and Prototype Implementations) in the EngD thesis for a detailed summary of purpose, input/output, and validation status.

@ Julius Mbaziira. All rights reserved.
Released for academic reference under a permissive license.

