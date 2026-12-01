# 2D Convolution and Image Filtering using CUDA
### Theme 4 | Team 7 | Parallel Computing

## 1. Project Overview

This project implements **2D Convolution and Image Filtering using CUDA** to study the performance difference between CPU-based and GPU-based image processing.

The project applies averaging (box) filters of different sizes to a grayscale image. The same image-processing operation is implemented using a CPU and three CUDA GPU approaches:

1. Basic CUDA convolution
2. CUDA convolution using Constant Memory
3. CUDA convolution using Shared-Memory Tiling

The execution times of these implementations are measured and compared to understand the benefits of GPU parallel processing and memory optimization.

## 2. Project Objectives

- Understand and implement 2D convolution for image processing.
- Implement averaging filters using 3×3, 5×5 and 7×7 masks.
- Develop a CPU-based reference implementation.
- Implement image convolution using CUDA GPU kernels.
- Optimize GPU processing using Constant Memory and Shared Memory.
- Compare CPU and GPU execution times.
- Verify the correctness of GPU outputs against CPU outputs.
- Analyze the speedup achieved through GPU parallelization.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| C++ | CPU implementation and project logic |
| NVIDIA CUDA C++ | GPU parallel processing |
| Python | Image preparation and conversion |
| Pillow (PIL) | Image processing and grayscale conversion |
| Visual Studio C++ Compiler | CUDA compilation on Windows |
| NVIDIA CUDA Toolkit | GPU programming and execution |
| Visual Studio Code | Code editing and project development |

## 4. Input Image and Preprocessing

A real lighthouse photograph is used as the input image.

The original photograph is converted into grayscale and resized to **1024 × 1024 pixels** using Python and the Pillow library.

The grayscale image is saved in PGM (Portable Gray Map) format because the CUDA C++ program reads PGM input.

### Image preprocessing steps

1. Load the original photograph.
2. Convert the image into grayscale.
3. Resize it to 1024 × 1024 pixels.
4. Save it as `test_image.pgm`.
5. Load the prepared image into the CUDA program.

**Input file:** `input/input.jpg`

**Prepared image:** `input/test_image.pgm`

## 5. Understanding 2D Convolution

2D convolution is an image-processing operation in which a small matrix called a filter or mask is applied to neighboring pixels.

In this project, an averaging filter is used.

For every pixel:
- The neighboring pixel values are collected.
- Their values are added.
- The sum is divided by the number of valid neighboring pixels.
- The average becomes the new output pixel value.

The operation is repeated throughout the image.

### Filter sizes used

| Filter | Number of neighboring pixels |
|---|---:|
| 3×3 | 9 |
| 5×5 | 25 |
| 7×7 | 49 |

A larger mask considers more neighboring pixels and generally produces a stronger smoothing effect.

**Boundary handling:** Pixels outside the image boundaries are ignored. Only valid neighboring pixels are included in the average.

## 6. Implementation Approaches

### A. CPU Convolution

A CPU-based convolution implementation is developed as the reference implementation.

It processes the image pixels using nested loops and calculates the average of neighboring pixels for each output pixel.

The CPU output is used to verify the correctness of the GPU implementations.

### B. Basic CUDA Convolution

The basic CUDA implementation uses GPU threads to process image pixels in parallel.

- Each thread calculates one output pixel.
- Threads access neighboring pixels from global memory.
- A 16×16 thread block configuration is used.

This implementation acts as the baseline GPU implementation.

### C. Constant Memory Optimization

CUDA Constant Memory is used to store the convolution filter coefficients.

- Filter coefficients are stored in a read-only CUDA constant-memory array.
- The coefficients remain unchanged during kernel execution.
- GPU threads access the stored coefficients while performing convolution.

This approach demonstrates the use of constant memory for filter data.

### D. Shared-Memory Tiling Optimization

Shared Memory is used to reduce repeated global-memory accesses.

- Threads in a CUDA block cooperatively load image pixels into shared memory.
- A tile of image data, including surrounding halo pixels, is loaded.
- Threads reuse the shared pixel data while calculating output pixels.
- Synchronization ensures that the tile is loaded before computation begins.

The implementation uses a 16×16 output tile and supports the 3×3, 5×5 and 7×7 masks.

## 7. Project Workflow

The complete workflow is:

1. Select the original lighthouse photograph.
2. Convert the photograph into a 1024×1024 grayscale image.
3. Save the prepared image in PGM format.
4. Load the image into the C++ CUDA program.
5. Perform CPU convolution.
6. Perform Basic CUDA convolution.
7. Perform Constant-Memory CUDA convolution.
8. Perform Shared-Memory CUDA convolution.
9. Compare GPU outputs against the CPU reference.
10. Measure execution times and calculate speedups.
11. Save the filtered images.
12. Convert the output PGM images into PNG format for visualization.

## 8. Performance Evaluation

The implementations are evaluated using three different filter sizes.

The execution times are measured in milliseconds (ms).

### Experimental Results

Input image: 1024 × 1024 grayscale image

| Mask | CPU (ms) | Basic CUDA (ms) | Constant Memory (ms) | Shared Memory (ms) |
|---|---:|---:|---:|---:|
| 3×3 | 49.8333 | 1.18067 | 0.180544 | 0.164928 |
| 5×5 | 139.167 | 0.258048 | 0.251584 | 0.205216 |
| 7×7 | 300.377 | 0.345088 | 0.405568 | 0.304544 |

### Speedup Calculation

Speedup is calculated by dividing CPU execution time by GPU execution time.

**Formula:**

Speedup = CPU Execution Time / GPU Execution Time

### Observed Speedup

| Mask | Basic CUDA | Constant Memory | Shared Memory |
|---|---:|---:|---:|
| 3×3 | 42.2076× | 276.017× | 302.152× |
| 5×5 | 539.309× | 553.165× | 678.151× |
| 7×7 | 870.434× | 740.632× | 986.316× |

*Note: These are the measured results from one successful experimental run. Execution times and speedups may vary depending on GPU conditions, clock frequency and measurement overhead.*

### Performance Observation

- GPU implementations achieved lower execution times than the CPU reference in the recorded experiment.
- Constant Memory provided an alternative approach for storing filter coefficients.
- Shared-Memory Tiling achieved the lowest measured GPU kernel time for all three filter sizes in this run.
- The highest observed speedup was **986.316×**, achieved by the Shared-Memory implementation with the 7×7 mask.

## 9. Correctness Verification

The CPU implementation is used as the reference to verify GPU output correctness.

Each GPU output is compared pixel-by-pixel with the corresponding CPU output.

The mismatch count represents the number of pixels whose values differ between the CPU and GPU results.

### Verification Results

| Filter Size | Basic CUDA | Constant Memory | Shared Memory |
|---|---|---|---|
| 3×3 | 0 mismatches | 0 mismatches | 0 mismatches |
| 5×5 | 0 mismatches | 0 mismatches | 0 mismatches |
| 7×7 | 0 mismatches | 0 mismatches | 0 mismatches |

**Result:** All tested GPU implementations produced outputs matching the CPU reference.

## 10. Output Images

The project generates filtered images for all three filter sizes and implementations.

The output images are saved in PGM format in the `output` directory and converted into PNG format for easy viewing.

Generated image files include:

- `cpu_3x3.png`
- `cpu_5x5.png`
- `cpu_7x7.png`
- `gpu_3x3.png`
- `gpu_5x5.png`
- `gpu_7x7.png`
- `gpu_constant_3x3.png`
- `gpu_constant_5x5.png`
- `gpu_constant_7x7.png`
- `gpu_shared_3x3.png`
- `gpu_shared_5x5.png`
- `gpu_shared_7x7.png`
- `input_image.png`

The images can be found in `results/images/`.

## 11. Project Directory Structure

```text
CUDA_Theme4/
│
├── input/
│   ├── input.jpg
│   └── test_image.pgm
│
├── output/
│   ├── cpu_3x3.pgm
│   ├── cpu_5x5.pgm
│   ├── cpu_7x7.pgm
│   ├── gpu_3x3.pgm
│   ├── gpu_5x5.pgm
│   ├── gpu_7x7.pgm
│   ├── gpu_constant_3x3.pgm
│   ├── gpu_constant_5x5.pgm
│   ├── gpu_constant_7x7.pgm
│   ├── gpu_shared_3x3.pgm
│   ├── gpu_shared_5x5.pgm
│   └── gpu_shared_7x7.pgm
│
├── results/
│   └── images/
│       ├── input_image.png
│       ├── cpu_3x3.png
│       ├── cpu_5x5.png
│       ├── cpu_7x7.png
│       ├── gpu_3x3.png
│       ├── gpu_5x5.png
│       ├── gpu_7x7.png
│       ├── gpu_constant_3x3.png
│       ├── gpu_constant_5x5.png
│       ├── gpu_constant_7x7.png
│       ├── gpu_shared_3x3.png
│       ├── gpu_shared_5x5.png
│       └── gpu_shared_7x7.png
│
├── src/
│   └── convolution.cu
│
├── presentation/
│
├── prepare_image.py
├── convert_images.py
└── README.md
```

## 12. Requirements

Before running the project, ensure the following are installed:

- Windows operating system
- NVIDIA GPU with CUDA support
- NVIDIA GPU driver
- NVIDIA CUDA Toolkit (`nvcc`)
- Visual Studio C++ build tools
- Python 3
- Pillow library

Install Pillow using:

```bash
py -m pip install pillow
```

## 13. How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd CUDA_Theme4
```

### Step 2: Prepare the input image

Ensure the original image is present at:

```text
input/input.jpg
```

Run:

```bash
py prepare_image.py
```

This creates:

```text
input/test_image.pgm
```

### Step 3: Compile the CUDA program

Open the **x64 Native Tools Command Prompt for Visual Studio**.

Navigate to the project directory:

```cmd
cd /d C:\CUDA_Theme4
```

Compile the program:

```cmd
nvcc -arch=sm_86 -std=c++17 src\convolution.cu -o src\convolution.exe
```

Note: The `sm_86` architecture flag is configured for the GPU used during this experiment. Change it if compiling for a different GPU architecture.

### Step 4: Run the CUDA program

```cmd
src\convolution.exe
```

The program performs CPU and GPU convolution for all three mask sizes and displays execution times, speedups and mismatch counts.

### Step 5: Convert output images into PNG

Return to the project directory in the VS Code terminal and execute:

```bash
py convert_images.py
```

The converted images are saved in:

```text
results/images/
```

## 14. Conclusion

This project demonstrates the use of CUDA parallel computing for 2D convolution and image filtering.

CPU convolution was implemented as a reference, followed by three GPU implementations: Basic CUDA, Constant Memory and Shared-Memory Tiling.

The experiment was performed using a 1024×1024 grayscale lighthouse image with 3×3, 5×5 and 7×7 averaging masks.

The results demonstrated that GPU processing significantly reduced execution time compared with the CPU reference in the recorded experiment.

All GPU implementations produced matching outputs with zero mismatches. Shared-Memory Tiling achieved the best measured performance among the tested GPU approaches.

The project helped demonstrate the importance of GPU parallelism and memory optimization in image-processing applications.

## 15. Team Members

**Theme 4 – Team 7**

- Shravya S A
- Tanmayee A K
- Mansi D

---

### Project Status

**Implementation and experimental execution completed successfully.**

- CPU convolution: Completed
- Basic CUDA convolution: Completed
- Constant-Memory optimization: Completed
- Shared-Memory Tiling optimization: Completed
- Performance comparison: Completed
- Correctness verification: Completed
- Output image generation: Completed

**Thank you!**
