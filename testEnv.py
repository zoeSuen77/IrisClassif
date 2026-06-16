# test_env.py
# 用于测试鸢尾花机器学习项目的 Python 环境是否配置成功

import sys

print("=" * 50)
print("Python Environment Test")
print("=" * 50)

# 1. 检查 Python 版本
print("Python version:")
print(sys.version)
print("-" * 50)

# 2. 测试常用数据处理库
try:
    import numpy as np
    print("NumPy installed successfully.")
    print("NumPy version:", np.__version__)
except ImportError:
    print("NumPy is not installed.")

try:
    import pandas as pd
    print("Pandas installed successfully.")
    print("Pandas version:", pd.__version__)
except ImportError:
    print("Pandas is not installed.")

# 3. 测试可视化库
try:
    import matplotlib
    print("Matplotlib installed successfully.")
    print("Matplotlib version:", matplotlib.__version__)
except ImportError:
    print("Matplotlib is not installed.")

try:
    import seaborn as sns
    print("Seaborn installed successfully.")
    print("Seaborn version:", sns.__version__)
except ImportError:
    print("Seaborn is not installed.")

# 4. 测试机器学习库
try:
    import sklearn
    print("Scikit-learn installed successfully.")
    print("Scikit-learn version:", sklearn.__version__)
except ImportError:
    print("Scikit-learn is not installed.")

# 5. 测试是否能加载 Iris 数据集
try:
    from sklearn.datasets import load_iris

    iris = load_iris()
    print("-" * 50)
    print("Iris dataset loaded successfully.")
    print("Number of samples:", iris.data.shape[0])
    print("Number of features:", iris.data.shape[1])
    print("Feature names:", iris.feature_names)
    print("Target names:", iris.target_names)

except Exception as e:
    print("Failed to load Iris dataset.")
    print("Error:", e)

print("=" * 50)
print("Environment test finished.")
print("=" * 50)