# 数据集 2：GitHub 用户—项目网络的 SVD 使用说明

## 1. 数据集来源与选择理由

本次选择 Network Repository 中的 `rec-github`，数据页名称为 GitHub user-project authorship network。页面说明这是用户—项目二部网络，边表示用户参与项目；网络文件标记为无权边。它适合本题，因为矩阵的两侧分别是用户和项目，可以和数据集 1 的“用户 × 饭店”矩阵用同一套稀疏 SVD 思路处理，而且两侧节点都超过作业要求的 10,000。

- 数据说明页：[rec-github 数据页](https://networkrepository.com/rec-github.php)
- 下载压缩包：[rec-github.zip](https://nrvis.com/download/data/rec/rec-github.zip)
- 数据引用：Rossi 和 Ahmed 的 Network Data Repository（AAAI, 2015）。若在报告中使用该数据，请按数据页的引用要求注明来源。

压缩包内有 `rec-github.edges` 和 `readme.html`。本地边文件大小约 4.62 MB，共 440,237 行。核对后，每行是一对不同的用户和项目 ID，没有重复的用户—项目组合。

## 2. `rec-github.edges` 每列是什么意思

文件没有表头，每行有两列，列之间由空格分开：

~~~text
用户ID 项目ID
1 1
2 2
3 3
~~~

第一列是用户 ID，第二列是项目 ID。每行表示该用户和该项目之间存在一条参与关系。例如 `17 42` 表示用户 17 参与了项目 42。文件没有第三列边权，也没有分类标签；由于官方把边定义为无权边，构造矩阵时把每条边的值记为 1。

| 字段 | 含义 | 在矩阵中的用途 |
|---|---|---|
| 第 1 列 | 用户 ID | 映射为矩阵行下标 |
| 第 2 列 | 项目 ID | 映射为矩阵列下标 |
| 边记录本身 | 用户参与项目 | 对应矩阵元素设为 1 |

这里的两个 ID 是分属不同节点类型的编号。两个列中可能出现相同的数字，但例如“用户 5”和“项目 5”是两个不同节点。因此必须分别给用户 ID、项目 ID 编号，不能把两列拼成同一套节点编号。

## 3. 本地文件统计与矩阵大小

根据下载文件逐列统计：

| 项目 | 数量 |
|---|---:|
| 用户侧不同 ID | 56,519 |
| 项目侧不同 ID | 120,867 |
| 用户—项目连接 | 440,237 |
| 矩阵形状 | 56,519 × 120,867 |
| 重复连接 | 0 |

两侧的 ID 有间隔，并非从 0 开始连续编号。程序用 `np.unique(..., return_inverse=True)` 分别把原始用户 ID 和项目 ID 映射成从 0 开始的连续下标，再建立矩阵。保存坐标时也一并保存原始 ID，这样可以知道降维坐标对应哪个用户或项目。

数据页显示的总节点数约为 121.7K，这是把文件中的数值 ID 当作同一个节点编号集合统计的数量。对于本题要求的二部矩阵，应按节点类型分别统计两列，所以行数和列数采用上表的 56,519 与 120,867。这样两侧都满足至少 10,000 个 ID 的要求。

矩阵定义为：

~~~text
A[用户行, 项目列] = 1   如果文件中有这条用户—项目连接
A[用户行, 项目列] = 0   如果没有这条连接
~~~

稠密矩阵会有约 68 亿个位置，但实际只有 44 万条边，所以代码使用稀疏矩阵，只保存出现的连接。

## 4. SVD 在这份数据上的用法

程序计算 `A ≈ U₁₀ Σ₁₀ V₁₀ᵀ`。其中 `U` 的每一行对应一位用户，`V` 的每一行对应一个项目，每行各有 10 个新维度坐标。代码分别把用户坐标和项目坐标的相邻维度画成散点图：第 1、2 维一直到第 9、10 维。两类节点各 9 张，共 18 张图。

图上一个点代表一个用户或项目。点的位置用于观察节点在所选两个 SVD 维度上的坐标；它不是 GitHub 地理位置、项目质量或用户活跃度的直接读数。SVD 维度是从连接结构中提取的潜在方向，不能只凭维度编号赋予业务含义。

## 5. 文件位置与运行方法

将下载的 `rec-github.zip` 解压到项目根目录的 `rec-github_dataset2` 文件夹，目录中应有：

~~~text
rec-github_dataset2\rec-github.edges
rec-github_dataset2\readme.html
~~~

项目根目录脚本 `svd_spectral_subspace_plot.py` 已切换到数据集 2。脚本中保留了数据集 1 的路径注释；当前启用的路径为 `rec-github_dataset2\rec-github.edges`。

安装依赖并运行：

~~~powershell
python -m pip install numpy scipy matplotlib
python .\svd_spectral_subspace_plot.py
~~~

程序输出到 `rec_github_svd_output`：

| 输出 | 内容 |
|---|---|
| `rec_github_svd_k10.npz` | `U`、前 10 个奇异值、`V`，以及与坐标行对应的原始 `user_ids`、`project_ids` |
| `figures\users_01_vs_02.png` 等 9 张 | 用户在 9 组相邻维度上的散点图 |
| `figures\projects_01_vs_02.png` 等 9 张 | 项目在 9 组相邻维度上的散点图 |

保存坐标后，可用下面的代码查看形状和某个点的原始 ID：

~~~python
import numpy as np

data = np.load(r".\rec_github_svd_output\rec_github_svd_k10.npz")
print(data["U"].shape)  # 用户数 × 10
print(data["V"].shape)  # 项目数 × 10
print(data["user_ids"][0], data["U"][0])
print(data["project_ids"][0], data["V"][0])
~~~

## 6. 数据集 1 与数据集 2 的代码关系

两份数据的主体流程相同：读边列表、建稀疏矩阵、取前 10 个奇异维度、画 U 和 V 的坐标。区别是输入列数和 ID 编号方式：数据集 1 有三列且 ID 从 0 连续编号；数据集 2 有两列且两侧 ID 有间隔。因此数据集 2 需要把两个端点 ID 分别映射为连续矩阵下标，并把边权设为 1。脚本已按数据集 2 的文件格式完成这一步。
