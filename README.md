# 🌱 What to Plant?

### Smart Agricultural Land & Irrigation Optimization in Egypt

**What to Plant?** is an interactive web application designed to support better agricultural decision-making in Egypt by optimizing the allocation of agricultural land and irrigation water using **Linear Programming** and **Operations Research** techniques.

The idea is simple: instead of relying only on estimation, the application analyzes available resources and agricultural constraints to recommend an optimal crop allocation that maximizes the total economic return.

---

## 🎯 Project Overview

The project addresses the challenge of limited agricultural resources, particularly:

- Available agricultural land.
- Irrigation water resources.
- Maximum planting limits for specific crops.
- Minimum required planting areas for certain crops.

The application uses a mathematical optimization model to evaluate possible alternatives and identify the best solution based on the provided data and constraints.

## 🌾 Supported Crops

The current model focuses on three major crops:

- **Cotton**
- **Rice**
- **Maize**

## ⚙️ Key Features

- **Agricultural Optimization:** Finds the optimal allocation of agricultural land.
- **Water Resource Management:** Considers irrigation water limitations when making decisions.
- **Linear Programming:** Formulates the agricultural problem as a mathematical optimization model.
- **Simplex Method:** Solves the optimization problem to find the optimal solution.
- **Big-M Method:** Handles constraints that require artificial variables.
- **Duality Analysis:** Examines the dual model and evaluates the value of available resources.
- **Sensitivity Analysis:** Studies how changes in resources and model parameters affect the optimal solution.
- **Interactive Interface:** Presents results through an interactive and user-friendly interface.
- **Arabic & English Support:** Provides bilingual application support.

## 🧮 Mathematical Model

The project is based on a **Linear Programming** model.

**Objective:** Maximize the total agricultural net return.

\[
\text{Maximize } Z = \sum_{i=1}^{n} c_i x_i
\]

Subject to resource and agricultural constraints:

\[
Ax \leq b
\]

\[
x_i \geq 0
\]

Where:

- \(x_i\): Land allocated to each crop.
- \(c_i\): Net return per feddan.
- \(b\): Available resources and constraint limits.
- \(A\): Resource consumption and constraint coefficients.

## 🛠️ Technologies Used

- **Python** — Core programming language.
- **Streamlit** — Interactive web application framework.
- **Linear Programming** — Mathematical optimization technique.
- **Operations Research** — Optimization and decision-making methods.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
```

### 2. Navigate to the project folder

```bash
cd <PROJECT-FOLDER>
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app2.py
```

> Make sure Python is installed and all required dependencies are available before running the application.

## 🎓 Academic Context

This project was developed as part of the **Operations Research** course at:

**Tanta National University**  
Faculty of Computers and Artificial Intelligence

It demonstrates how mathematical optimization techniques can be applied to a real-world agricultural resource allocation problem.

## 👨‍💻 Developed By

**Mostafa Mohamed Maamoun**

Operations Research Project

---

*Turning mathematical models into smarter agricultural decisions.* 🌱
