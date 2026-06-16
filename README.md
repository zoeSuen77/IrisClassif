# 基于鸢尾花数据集的机器学习分类与可视化系统

本项目基于经典 Iris 鸢尾花数据集，完成一个可演示的机器学习分类与可视化系统。系统包含数据加载、训练集/测试集划分、KNN/Decision Tree/Logistic Regression 三类模型训练、模型评估、模型保存和 Streamlit 交互式预测页面。用户可以选择模型，输入 4 个花朵特征，并获得预测类别与置信度。

## 数据集说明

Iris 数据集共有 150 条样本，包含 setosa、versicolor、virginica 三种鸢尾花，每类 50 条。每条样本包含 4 个数值特征，单位为厘米：

- sepal length
- sepal width
- petal length
- petal width

项目使用 `train_test_split(test_size=0.2, random_state=42)` 将数据划分为训练集和测试集，即 120 条训练样本、30 条测试样本。训练和评估使用同一固定划分，评估阶段只使用测试集，避免训练集和测试集混用。

## 安装依赖

建议使用 Python 3.10+。在项目根目录执行：

```bash
pip install -r requirements.txt
```

主要依赖包括：

- scikit-learn
- streamlit
- pandas
- matplotlib
- joblib
- numpy

## 运行方式

在项目根目录依次运行：

```bash
python src/train.py
python src/evaluate.py
streamlit run app/app.py
```

旧入口 `src/train_models.py` 和 `src/evaluate_models.py` 仍然可用，内部会调用新的标准入口。

## 项目结构

```text
data/
  iris_full.csv
  train.csv
  test.csv
models/
  KNN.pkl
  DecisionTree.pkl
  LogisticRegression.pkl
  best_model.pkl
src/
  train.py
  evaluate.py
  loadData.py
app/
  app.py
docs/
  confusion_matrix.png
  classification_report.txt
README.md
```

## 功能说明

- `src/loadData.py`：加载 Iris 数据集，生成完整数据、训练集和测试集 CSV 文件。
- `src/train.py`：训练 KNN、Decision Tree、Logistic Regression，并保存为 `.pkl` 模型文件。
- `src/evaluate.py`：计算 Accuracy、Precision、Recall、F1-score，保存 `classification_report.txt`、`confusion_matrix.png` 和 `model_comparison.csv`。
- `app/app.py`：Streamlit 可视化系统，支持模型选择、四个特征输入、预测类别输出、置信度展示、评估表格和混淆矩阵展示。
- `docs/project_report.md`：项目报告，说明数据集、模型、评估结果、系统设计和改进方向。

## 当前实验结果

在固定 80/20 数据划分下，三个模型在测试集上的 Accuracy、Precision、Recall 和 F1-score 均达到 1.0000。由于 Iris 数据集规模较小，单次划分结果只作为课程项目演示和基础实验参考，后续可使用交叉验证和参数搜索进一步验证泛化能力。
