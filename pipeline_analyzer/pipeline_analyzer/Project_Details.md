# Jupyter Notebook Pipeline Analyzer 项目详细分析

## 一、项目概述

这是一个基于机器学习的自动化工具，用于分析和标注 Jupyter Notebook 中的数据科学工作流阶段。项目结合了启发式规则（Heuristics）和 XGBoost 机器学习模型，实现对代码单元格的智能分类。

## 二、核心功能目标

系统能够自动识别并标注 8 种数据科学活动类型：
1. **setup_notebook** - 环境设置（导入库、配置等）
2. **ingest_data** - 数据导入
3. **process_data** - 数据处理
4. **train_model** - 模型训练
5. **evaluate_model** - 模型评估
6. **visualize_data** - 数据可视化
7. **validate_data** - 数据验证
8. **transfer_results** - 结果传输

## 三、完整流程分析

### 3.1 训练阶段流程

#### 步骤 1：数据准备
- **数据来源**：从 KgTorrent 数据集中选取 120 个 notebook 作为训练数据（1067 个 notebook 被排除，避免与评估集重叠）
- **数据格式**：JSON 文件，包含代码单元格及其人工标注的标签（tags）

#### 步骤 2：数据预处理（NLP 预处理）
训练数据经过 `preprocess_source_cell_nlp()` 函数处理，包括以下步骤：

```python
# 预处理流程（按顺序执行）
1. clean_notebook_from_comments()     # 删除注释
2. clean_notebook_from_newlines()     # 删除换行符
3. delete_paths()                      # 路径标准化（替换为 "path"）
4. clear_prints()                      # 清理 print 语句（添加 CHECKPOINT 标记）
5. rename_const()                      # 常量重命名（添加 SETUP 标记）
6. rename_imports()                    # 导入语句处理（添加 SETUP 标记）
7. rename_slicing_assignments()        # 切片赋值处理（替换为 SLICE）
8. rename_magic_commands()             # Magic 命令处理（添加 SETUP 标记）
9. rename_assignments()                # 赋值语句规范化（变量名替换为 ASSIGN）
10. rename_implicit_returns()          # 隐式返回处理（添加 CHECKPOINT 标记）
```

**预处理的目的**：
- 标准化代码表示，减少对具体变量名、路径等的依赖
- 提取结构化的代码模式（如导入、赋值、打印等）
- 为模型提供更通用的特征

#### 步骤 3：生成训练 CSV 文件
`create_new_trainings_csvs()` 函数为每个活动类型创建一个 CSV 文件：

**CSV 格式**：
- `content`: 预处理后的代码文本（用空格连接的列表）
- `tag`: 二分类标签（1 = 属于该类别，0 = 不属于）
- `content_original`: 原始代码内容

**示例数据**：
```csv
content,tag,content_original
"ASSIGN = pd.read_csv('path')",0,"train_df = pd.read_csv('/kaggle/input/global-wheat-detection/train.csv')"
```

每个活动类型都有独立的 CSV 文件，例如：
- `train_model_shuffled_b1_b2_concat-2023-10-30.csv`
- `ingest_data_shuffled_b1_b2_concat-2023-10-30.csv`
- 等等...

#### 步骤 4：XGBoost 模型训练

`cv_model()` 函数（在 `machine_learning_model.py` 中）为每个活动类型训练独立的二分类器：

**训练流程**：

1. **数据加载**：
   ```python
   df3 = pd.read_csv(f"./.../{word}_shuffled_b1_b2_concat-{date}.csv")
   ```

2. **类别不平衡处理**（上采样）：
   ```python
   # 识别多数类和少数类
   # 对少数类进行上采样（resample），使其数量与多数类相等
   df_minority_upsampled = resample(df_minority, replace=True, 
                                     n_samples=df_majority.shape[0])
   df3 = pd.concat([df_majority, df_minority_upsampled])
   ```

3. **数据划分**：
   ```python
   x_train, x_test, y_train, y_test = train_test_split(
       train_sentences, train_tags, 
       test_size=0.2, random_state=123, stratify=train_tags
   )
   ```

4. **特征向量化**：
   ```python
   # 使用 CountVectorizer 将文本转换为特征向量
   # REGEX = r"(?u)[a-zA-Z]{1,}|[=[\]_]"  # 匹配单词和特殊字符
   count_vectorizer = CountVectorizer(lowercase=False, token_pattern=REGEX)
   cv_train_vectors = count_vectorizer.fit_transform(x_train)
   cv_test_vectors = count_vectorizer.transform(x_test)
   ```

5. **模型训练**：
   ```python
   classifier = XGBClassifier(
       learning_rate=grid_config["learning_rate"],  # 每个活动类型有不同学习率
       objective="binary:logistic",
       n_jobs=-1,
       verbosity=0
   )
   classifier.fit(cv_train_vectors, y_train)
   ```

6. **模型评估**：
   ```python
   y_test_pred = classifier.predict(cv_test_vectors)
   print(classification_report(y_test, y_test_pred))
   ```

7. **模型保存**：
   ```python
   # 保存 vectorizer 和模型
   joblib.dump(count_vectorizer, f"vectorizer_{word}_boost-{date}.joblib")
   classifier.save_model(f"model_{word}_boost-{date}.json")
   ```

**每个活动类型的学习率配置**：
```python
CONFIGS = {
    "setup_notebook": {"learning_rate": 0.29},
    "ingest_data": {"learning_rate": 0.24},
    "process_data": {"learning_rate": 0.17},
    "train_model": {"learning_rate": 0.16},
    "evaluate_model": {"learning_rate": 0.26},
    "transfer_results": {"learning_rate": 0.01},
    "visualize_data": {"learning_rate": 0.24},
    "validate_data": {"learning_rate": 0.21},
}
```

### 3.2 推理阶段流程（标注新 Notebook）

#### 步骤 1：加载预训练模型
`load_pre_trained_models()` 函数加载所有 8 个活动类型的模型：
```python
for tag in ALL_TAGS.keys():
    classifier = xgb.XGBClassifier()
    classifier.load_model(f"model_{tag}_boost.json")
    CLASSIFIERS[tag] = classifier
    VECTORIZERS[tag] = joblib.load(f"vectorizer_{tag}_boost.joblib")
```

#### 步骤 2：预处理 Notebook
`pre_process_notebook_nlp()` 函数：
- 初始化启发式字典（为每个单元格创建活动评分字典）
- 对每个代码单元格应用相同的 NLP 预处理流程
- 保存预处理后的 notebook（可选，debug 模式）

#### 步骤 3：混合分类分析
`analyze_notebook_nlp_hybrid()` 函数遍历每个代码单元格，调用 `run_source_nlp_hybrid_heuristics()`：

**混合分类逻辑**（`machine_learning_prediction_hybrid()`）：

1. **启发式规则优先**：
   - **Setup Notebook**: 如果代码中包含 "SETUP" 标记 → 直接标记为 setup_notebook
   - **Visualize Data**: 如果单元格输出类型为 "display_data" → 直接标记为 visualize_data
   - **Validate Data**: 如果代码中包含 "CHECKPOINT" 标记 → 直接标记为 validate_data

2. **机器学习预测**（如果启发式规则未匹配）：
   - 对于 **setup_notebook**, **visualize_data**, **validate_data**：
     - 使用对应的 XGBoost 模型进行预测
   
   - 对于 **explicit models**（5 个活动类型）：
     ```python
     EXPLICIT_MODELS = {
         "ingest_data", "process_data", "train_model", 
         "evaluate_model", "transfer_results"
     }
     ```
     - 对每个 explicit model，使用对应的 XGBoost 分类器预测
     - 将预测结果（0 或 1）存储到单元格的活动评分字典中

3. **活动评分存储**：
   每个单元格都有一个 `activities` 字典，存储每个活动类型的评分：
   ```python
   CELLS[cell_number]["activities"] = {
       "setup_notebook": -999,  # -999 表示未检测到
       "ingest_data": 0 or 1,   # 0 或 1 表示预测结果
       ...
   }
   ```

#### 步骤 4：生成标签
`post_process_notebook_nlp()` 函数：
1. `make_labels()` 从启发式字典中提取所有评分 > 0 的活动类型
2. `insert_tags()` 将标签插入到 notebook 中：
   - **Tags 模式**：直接在单元格 metadata 中添加 tags
   - **Headers 模式**：在单元格前插入 Markdown 标题单元格

#### 步骤 5：保存标注后的 Notebook
保存为 `.ipynb` 文件到输出目录

## 四、训练数据详解

### 4.1 数据来源
- **训练集**：120 个 notebook（来自 KgTorrent 数据集）
- **验证集**：120 个 notebook（与训练集不重叠）
- **评估集**：1000+ 个 notebook + HeaderGen 数据集

### 4.2 训练数据格式

**JSON 格式（预处理前）**：
```json
{
    "content": [
        {
            "tags": ["setup_notebook", "validate_data"],
            "source": ["import os\n", "print(os.listdir('../input'))"]
        },
        {
            "tags": ["ingest_data"],
            "source": ["df = pd.read_csv('data.csv')"]
        }
    ]
}
```

**CSV 格式（训练时）**：
```csv
content,tag,content_original
"SETUP print(ASSIGN)",1,"import os\nprint(os.listdir('../input'))"
"ASSIGN = pd.read_csv('path')",0,"df = pd.read_csv('/kaggle/input/data.csv')"
```

- `content`: 预处理后的文本（所有预处理步骤后的结果，用空格连接）
- `tag`: 二分类标签（1 = 属于该活动类型，0 = 不属于）
- `content_original`: 原始代码（用于参考）

### 4.3 数据预处理示例

**原始代码**：
```python
import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv('/kaggle/input/titanic/train.csv')
print(df.head())
```

**预处理后**：
```
SETUP SETUP ASSIGN = pd.read_csv('path') CHECKPOINT
```

预处理步骤说明：
1. `import pandas as pd` → `SETUP` (rename_imports)
2. `import numpy as np` → 删除（因为已有 SETUP）
3. `# Load the data` → 删除（clean_notebook_from_comments）
4. `/kaggle/input/titanic/train.csv` → `path` (delete_paths)
5. `df` → `ASSIGN` (rename_assignments)
6. `print(df.head())` → `CHECKPOINT` (clear_prints)

## 五、XGBoost 训练详解

### 5.1 模型架构
- **模型类型**：XGBoost 二分类器（XGBClassifier）
- **模型数量**：8 个独立模型（每个活动类型一个）
- **特征提取**：CountVectorizer（词袋模型）
- **特征模式**：`r"(?u)[a-zA-Z]{1,}|[=[\]_]"` （匹配单词和特殊字符）

### 5.2 训练参数
- **目标函数**：`binary:logistic`（二分类逻辑回归）
- **学习率**：每个活动类型独立配置（0.01 - 0.29）
- **工作线程**：`n_jobs=-1`（使用所有 CPU 核心）
- **类别不平衡处理**：上采样（resample）使少数类与多数类数量相等

### 5.3 训练流程总结
```
For each activity_type in [8种活动类型]:
    1. 加载该活动类型的训练 CSV
    2. 统计类别分布，进行上采样平衡
    3. 划分训练集/测试集（80/20，分层采样）
    4. CountVectorizer 向量化（fit + transform）
    5. XGBClassifier 训练（使用该活动类型的学习率）
    6. 在测试集上评估（classification_report）
    7. 保存模型和 vectorizer
```

### 5.4 模型输出
每个活动类型生成两个文件：
- `model_{activity}_boost.json` - XGBoost 模型（JSON 格式）
- `vectorizer_{activity}_boost.joblib` - CountVectorizer（用于特征提取）

## 六、系统运作机制

### 6.1 混合分类策略

系统采用**启发式规则 + 机器学习**的混合方法：

**优先级顺序**：
1. **启发式规则**（快速、准确）：
   - SETUP 标记 → setup_notebook
   - display_data 输出 → visualize_data  
   - CHECKPOINT 标记 → validate_data

2. **机器学习预测**（适用于复杂情况）：
   - 启发式未匹配时，使用 XGBoost 模型预测
   - 所有 explicit models 都通过 XGBoost 预测

**优势**：
- 启发式规则处理明显的模式（速度快）
- 机器学习处理复杂的、隐含的模式（准确度高）
- 两者结合提高整体性能和效率

### 6.2 推理流程示例

**输入 Notebook 单元格**：
```python
import pandas as pd
df = pd.read_csv('data.csv')
df.head()
```

**处理流程**：
1. **预处理**：
   ```
   SETUP ASSIGN = pd.read_csv('path') ASSIGN.head()
   ```

2. **启发式检查**：
   - 包含 "SETUP" → `activities["setup_notebook"] = 1`

3. **ML 预测**（对于 explicit models）：
   - ingest_data 模型预测 → `activities["ingest_data"] = 1`
   - process_data 模型预测 → `activities["process_data"] = 0`
   - train_model 模型预测 → `activities["train_model"] = 0`
   - ...

4. **标签生成**：
   ```python
   tags = ["setup_notebook", "ingest_data"]
   ```

5. **输出**：
   - 在单元格 metadata 中添加 tags，或
   - 在单元格前插入 Markdown 标题

### 6.3 批量处理流程

`start_pipeline_hybrid()` 函数支持批量处理：

```python
for notebook_file in input_directory:
    1. 加载 notebook (JSON)
    2. 备份原始 notebook（debug 模式）
    3. pre_process_notebook_nlp()  # 预处理
    4. analyze_notebook_nlp_hybrid()  # 分析
    5. post_process_notebook_nlp()  # 生成标签
    6. 保存标注后的 notebook
    7. 重置启发式字典
```

## 七、关键技术点

### 7.1 代码预处理的设计思想
- **抽象化**：将具体变量名、路径等抽象为通用标记（ASSIGN, path, SETUP）
- **模式提取**：保留代码结构特征（导入、赋值、打印等）
- **标准化