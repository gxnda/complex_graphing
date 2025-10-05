# Complex Function 3D Visualization

## Project Summary

A Python-based mathematical visualization tool that renders complex-valued functions in three-dimensional space using NumPy and Matplotlib. This project demonstrates advanced mathematical programming and data visualization techniques.

## Key Features

- **3D Complex Function Plotting**: Visualizes complex functions by mapping f(x + iz) to 3D coordinates where:
  - X-axis: Real part of input (Re(x))
  - Y-axis: Real part of output (Re(f(x + iz)))
  - Z-axis: Imaginary part of input (Im(x))

- **Flexible Function Support**: Accepts any complex-valued function including:
  - Polynomial functions (e.g., x², x³)
  - Trigonometric functions (e.g., sin(x))
  - Exponential functions (e.g., x^x)

- **Customizable Parameters**:
  - Adjustable domain boundaries for real and imaginary components
  - Configurable resolution for computation density
  - Tolerance settings for filtering output values

## Technical Implementation

- **Language**: Python 3
- **Core Libraries**: 
  - NumPy for numerical computations and vectorization
  - Matplotlib for 3D rendering and visualization
  - cmath for complex number operations

- **Object-Oriented Design**: Encapsulates visualization logic in a `Graph` class with methods for plotting and display

- **Efficient Computation**: Uses NumPy's vectorization to apply functions across complex number arrays efficiently

## Example Visualizations

The project includes pre-configured functions:
- `x_squared()`: Visualizes f(x) = x²
- `sin_plot()`: Visualizes f(x) = sin(x)
- `x_to_x()`: Visualizes f(x) = x^x

## CV Highlights

- Demonstrates proficiency in **scientific Python programming**
- Shows understanding of **complex analysis** and **mathematical visualization**
- Exhibits **object-oriented design** principles
- Applies **numerical computing** techniques with NumPy
- Creates **interactive 3D visualizations** with Matplotlib
