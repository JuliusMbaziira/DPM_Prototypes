#!/bin/bash

# Source file and executable
SOURCE_FILE="main_omp.cpp"
EXECUTABLE="main_omp"

# Set the number of OpenMP threads
export OMP_NUM_THREADS=10

# Compile the program with OpenMP support
echo "Compiling $SOURCE_FILE..."
g++ -fopenmp -o $EXECUTABLE $SOURCE_FILE -std=c++17 -O2

# Check if compilation was successful
if [ $? -eq 0 ]; then
    echo "Compilation successful. Running the program with $OMP_NUM_THREADS threads..."
    ./$EXECUTABLE
else
    echo "Compilation failed. Please check your code for errors."
fi

