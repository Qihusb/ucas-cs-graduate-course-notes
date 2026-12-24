# 数据集 1 Yelp 的 SVD 降维与作图手册

## 1. 作业目标

本手册只处理数据集 1。需要把本地 Yelp 边列表转换成“用户 × 饭店”矩阵，计算前 10 个 SVD 维度，再把节点在新维度上的坐标画成散点图。

~~~text
边列表 -> 稀疏矩阵 A -> 截断 SVD：A ≈ U₁₀Σ₁₀V₁₀ᵀ -> 用户图和饭店图
~~~

数据集 1 和数据集 2 分别处理，不需要合并。

## 2. 数据是什么意思

输入文件位于：

~~~text
yelp.edgelist\yelp.edgelist
~~~

文件没有表头，每行三列：

~~~text
0 198 1
~~~

按题目说明，这表示用户 0 和饭店 198 之间有一条连接，边的值是 1。第三列不是标签。第一列属于用户 ID，第二列属于饭店 ID；它们是两类节点，不能合成同一套编号。

本地文件的实际统计如下：

| 项目 | 数量 |
|---|---:|
| 边记录 | 2,601,677 |
| 用户 | 686,556 |
| 饭店 | 85,539 |
| 矩阵形状 | 686,556 × 85,539 |
| 重复的用户—饭店组合 | 0 |

矩阵理论上有约 587 亿个位置，但只有约 260 万个连接，所以要用稀疏矩阵，只保存实际存在的连接。

## 3. 和课件的关系

《032 Linear Algebra》里的向量、内积、正交和矩阵知识，是理解分解结果的基础。《041 scalable ML: Dimension Reduction》直接讲 SVD、用户—物品矩阵和低秩近似。题目中 U 的每一行对应一个用户，V 的每一行对应一家饭店；每列代表一个新的潜在维度。

本手册按题目描述直接画 U 和 V 的列值，不乘奇异值。如果老师给出的坐标公式不同，应以原题公式为准。

## 4. 解题步骤和理由

### 第一步：读取边列表

使用 NumPy 读取三列整数。用户 ID 和饭店 ID 在本地文件中都从 0 连续编号，所以可以直接作为矩阵的行列下标。

### 第二步：构造稀疏矩阵

对每条边设置 A[用户ID, 饭店ID] = 边值。COO 格式方便根据行、列和值构造矩阵；转成 CSR 后用于后续稀疏矩阵运算。这样不会为没有连接的用户—饭店组合分配大量内存。

### 第三步：计算前 10 个维度

作业指定 K=10，因此使用稀疏 SVD 只计算 10 个维度，而不求完整分解。分解结果满足：

~~~text
A ≈ U @ diag(s) @ V.T
U 的形状：用户数 × 10
s 的长度：10
V 的形状：饭店数 × 10
~~~

稀疏 SVD 返回的维度按奇异值大小重新排序，使第 1 维对应最大的奇异值。

### 第四步：绘制坐标散点图

以用户图为例，U 第 1 列和第 2 列分别作为横纵坐标。每一行对应一个用户，因此一行就是一个点。饭店图同样使用 V 的列。

代码默认使用 9 组相邻维度：(1,2)、(2,3)、…、(9,10)。用户图 9 张，加上饭店图 9 张，共 18 张。你发来的题目文字中坐标组合的公式没有显示出来；如果老师要求的不是相邻维度，只需修改代码中的 pairs 这一行。

## 5. 运行方法

需要安装 NumPy、SciPy 和 Matplotlib。在项目目录打开 PowerShell，安装依赖：

~~~powershell
python -m pip install numpy scipy matplotlib
~~~

将下面的完整代码保存为项目根目录的 yelp_svd_dataset1.py，再运行：

~~~powershell
python .\yelp_svd_dataset1.py
~~~

程序默认读取项目目录下的 yelp.edgelist\yelp.edgelist。运行后会新建 yelp_svd_output 文件夹。

## 6. 完整代码

~~~python
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "yelp.edgelist" / "yelp.edgelist"
OUTPUT_PATH = ROOT / "yelp_svd_output"
FIGURE_PATH = OUTPUT_PATH / "figures"
K = 10

OUTPUT_PATH.mkdir(exist_ok=True)
FIGURE_PATH.mkdir(exist_ok=True)

# 每行依次是用户 ID、饭店 ID 和边的值。
edges = np.loadtxt(DATA_PATH, dtype=np.int32)
user_id = edges[:, 0]
restaurant_id = edges[:, 1]
value = edges[:, 2]

# 这份数据的两类 ID 都从 0 连续编号，可直接作为矩阵下标。
n_users = user_id.max() + 1
n_restaurants = restaurant_id.max() + 1

# 只存实际出现的用户-饭店连接，避免创建包含大量 0 的稠密矩阵。
A = coo_matrix(
    (value, (user_id, restaurant_id)),
    shape=(n_users, n_restaurants),
    dtype=np.float64,
).tocsr()

print(f"矩阵大小：{A.shape[0]:,} × {A.shape[1]:,}")
print(f"非零连接数：{A.nnz:,}")

# 只求前 10 个奇异维度，不计算完整 SVD。
U, s, Vt = svds(A, k=K, which="LM")

# 将维度按奇异值从大到小排列。
order = np.argsort(s)[::-1]
U = U[:, order]
s = s[order]
V = Vt[order, :].T

# 保存降维坐标，之后可以直接读取，不必重复计算 SVD。
np.savez(
    OUTPUT_PATH / "yelp_svd_k10.npz",
    U=U,
    singular_values=s,
    V=V,
)

# K=10 时按相邻维度绘制 9 组图；用户和饭店各 9 张，共 18 张。
pairs = [(i, i + 1) for i in range(K - 1)]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

for name, coordinates, matrix_name in [
    ("users", U, "U"),
    ("restaurants", V, "V"),
]:
    for x_dim, y_dim in pairs:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(
            coordinates[:, x_dim],
            coordinates[:, y_dim],
            s=1,
            alpha=0.16,
            linewidths=0,
        )
        ax.set_xlabel(f"{matrix_name} 第 {x_dim + 1} 维")
        ax.set_ylabel(f"{matrix_name} 第 {y_dim + 1} 维")
        ax.set_title(
            f"Yelp {name}: dimension {x_dim + 1} vs {y_dim + 1}"
        )
        ax.grid(True, linewidth=0.35, alpha=0.35)
        fig.tight_layout()

        filename = f"{name}_{x_dim + 1:02d}_vs_{y_dim + 1:02d}.png"
        fig.savefig(FIGURE_PATH / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

print(f"前 10 个奇异值：{s}")
print(f"坐标文件：{OUTPUT_PATH / 'yelp_svd_k10.npz'}")
print(f"18 张散点图：{FIGURE_PATH}")
~~~

## 7. 输出内容

运行后会生成：

| 输出 | 用途 |
|---|---|
| yelp_svd_output\yelp_svd_k10.npz | 保存 U、10 个奇异值和 V，方便检查坐标 |
| yelp_svd_output\figures\users_01_vs_02.png 等 9 张图 | 用户在 9 组维度上的分布 |
| yelp_svd_output\figures\restaurants_01_vs_02.png 等 9 张图 | 饭店在 9 组维度上的分布 |

程序会在窗口打印矩阵大小、非零连接数和前 10 个奇异值。正常情况下，矩阵大小应为 686,556 × 85,539，非零连接数应为 2,601,677。

如需查看保存的坐标，可以运行：

~~~python
import numpy as np

data = np.load(r".\yelp_svd_output\yelp_svd_k10.npz")
print(data["U"].shape)  # 用户数 × 10
print(data["singular_values"])
print(data["V"].shape)  # 饭店数 × 10
~~~

## 8. 结果解释和提交前检查

- 用户图中的每个点是一位用户；饭店图中的每个点是一家饭店。
- 横纵轴是 SVD 得到的两个新维度，不是原始用户 ID 或饭店 ID。
- 点靠近表示它们在这两个维度上的坐标相近；具体含义还需要结合 SVD 维度和数据结构解释。
- 奇异向量可能整体变号，因此图形左右翻转或上下翻转不一定表示计算错误。
- 这份数据规模较大，图中的点会很密；代码使用较小点和透明度展示整体分布。

提交前确认：

- 矩阵行对应用户，列对应饭店；
- K=10，整个过程没有把 A 转成稠密矩阵；
- U 图和 V 图的节点数量分别与用户数、饭店数一致；
- 输出图数为 18，坐标轴标明所用维度；
- 若原题明确列出了维度组合，代码中的 pairs 与题目一致。

