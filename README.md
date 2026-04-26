# Jupyter Notebook Cell Analyzer

一个用于自动分析和标注 Jupyter Notebook 代码单元格的工具。该项目采用启发式规则与机器学习模型相结合的混合方法，能够识别 notebook 中每个代码单元格所属的功能阶段。

## 特色功能

**可作为数据标注工具使用** - 本项目不仅能自动标注 notebook，还可以用于构建机器学习训练数据集。通过分析 notebook 中的代码单元格并自动分配标签，为后续的数据科学工作流分析、notebook 结构理解等研究提供高质量的标注数据。

## 支持的活动类型

工具能够识别以下 8 种 notebook 活动阶段：

| 标签 | 描述 |
|------|------|
| `setup_notebook` | notebook 设置阶段（import、环境配置、magic commands 等） |
| `ingest_data` | 数据导入/加载 |
| `process_data` | 数据预处理/清洗 |
| `train_model` | 模型训练 |
| `evaluate_model` | 模型评估 |
| `transfer_results` | 结果输出/保存 |
| `visualize_data` | 数据可视化（图表、绘图等） |
| `validate_data` | 数据验证/检查点 |

## 技术实现

采用**混合方法**（Hybrid Approach）：

- **启发式规则**：用于识别明确的代码模式，如 `import` 语句自动归类为 `setup_notebook`，带有 `display_data` 输出的单元格归类为 `visualize_data`
- **XGBoost 分类器**：用于处理更复杂的分类场景，每种活动类型都有独立的模型和 TF-IDF 向量化器

## 安装

```bash
pip install pipeline-analyzer
```

依赖项：
- click
- xgboost
- joblib
- scikit-learn
- tqdm

## 使用方法

### 基础用法

将需要标注的 Jupyter Notebook 文件（`.ipynb` 或 `.json` 格式）放入输入目录，运行：

```bash
pipeline-analyzer label_notebooks --path ./inputs/
```

标注完成后，输出文件将保存在 `outputs/` 目录中，每个单元格会被添加相应的标签。

### 命令行选项

| 命令 | 说明 |
|------|------|
| `label_notebooks` | 标注指定目录中的所有 notebook |
| `bench` | 性能基准测试 |
| `eval` | 评估模型性能 |
| `new` | 生成新的训练数据并重新训练模型 |

### 输出格式

标注后的 notebook 可以选择两种输出模式：

- **Tags 模式**（默认）：在单元格 metadata 中添加 `tags` 字段
- **Headers 模式**：在代码单元格前插入 Markdown 标题单元格，显示活动标签

## 项目结构

```
pipeline_analyzer/
├── jn_analyzer/
│   ├── hybrid_workflow.py    # 核心标注流程
│   ├── heuristics.py         # 启发式规则实现
│   ├── machine_learning_model.py  # ML 模型训练
│   ├── evaluation.py         # 评估与验证
│   ├── utils.py              # 预处理与工具函数
│   ├── constants.py          # 常量与配置
│   ├── cli/
│   │   └── main_cli.py       # 命令行入口
│   └── resources/
│       ├── models/           # 预训练模型
│       ├── training_data/    # 训练数据集
│       └── validation_data/  # 验证数据集
```

## 数据标注应用

本项目特别适合以下场景：

1. **构建训练数据集**：自动标注大量 notebook，快速生成机器学习训练数据
2. **Notebook 结构分析**：理解 notebook 的执行流程和功能组织
3. **数据科学工作流研究**：分析数据科学家的工作模式和 notebook 编写习惯
4. **代码质量评估**：检查 notebook 是否遵循良好的结构化实践

## 模型性能

基于 1000+ notebook 的验证数据集，模型在以下指标上表现良好：

- Macro F1 Score: ~0.85+
- Positive Class F1 Score: ~0.90+

详细评估结果可运行 `pipeline-analyzer eval` 查看。

## 许可证

MIT License