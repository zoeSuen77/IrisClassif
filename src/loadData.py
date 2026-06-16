from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path

def get_iris_data():
    """
    加载鸢尾花数据集
    """
    iris = load_iris()

    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    return X, y, feature_names, target_names


def get_iris_dataframe():
    """
    将鸢尾花数据转换成 DataFrame
    """
    X, y, feature_names, target_names = get_iris_data()

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    df["species"] = df["target"].apply(lambda i: target_names[i])

    return df


def split_iris_data(test_size=0.2, random_state=42):
    """
    划分训练集和测试集
    """
    X, y, feature_names, target_names = get_iris_data()
    X = pd.DataFrame(X, columns=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test, feature_names, target_names


def save_iris_data_to_files(test_size=0.2, random_state=42):
    """
    将完整数据集、训练集、测试集保存到 src 同级的 data 文件夹中
    """

    # 当前文件 loadData.py 所在目录：src
    current_dir = Path(__file__).resolve().parent

    # src 的上一级目录，也就是项目主目录 IrisClassif
    project_root = current_dir.parent

    # data 文件夹路径：IrisClassif/data
    data_dir = project_root / "data"

    # 如果 data 文件夹不存在，就自动创建
    data_dir.mkdir(exist_ok=True)

    # 获取完整 DataFrame
    df = get_iris_dataframe()

    # 保存完整数据集
    full_path = data_dir / "iris_full.csv"
    df.to_csv(full_path, index=False, encoding="utf-8-sig")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test, feature_names, target_names = split_iris_data(
        test_size=test_size,
        random_state=random_state
    )

    # 转成训练集 DataFrame
    train_df = pd.DataFrame(X_train, columns=feature_names)
    train_df["target"] = y_train
    train_df["species"] = train_df["target"].apply(lambda i: target_names[i])

    # 转成测试集 DataFrame
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df["target"] = y_test
    test_df["species"] = test_df["target"].apply(lambda i: target_names[i])

    # 保存训练集和测试集
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

    print("数据已成功保存到 data 文件夹：")
    print("完整数据集:", full_path)
    print("训练集:", train_path)
    print("测试集:", test_path)

    print("\n训练集大小:", train_df.shape)
    print("测试集大小:", test_df.shape)


if __name__ == "__main__":
    df = get_iris_dataframe()

    print("===== 鸢尾花数据集前 5 行 =====")
    print(df.head())

    print("\n===== 数据集基本信息 =====")
    print("样本数量:", df.shape[0])
    print("特征数量:", 4)
    print("类别名称:", df["species"].unique())

    print("\n===== 保存数据文件 =====")
    save_iris_data_to_files()
