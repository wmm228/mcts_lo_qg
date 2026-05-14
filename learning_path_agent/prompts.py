
path_generation_prompt = """
你是一位经验丰富的数学教育专家。你的任务是设计一条循序渐进的学习路径。

当前状态：
我们正在构建一个从基础到高阶的学习路径。
目标知识点：{concepts}
最终目标能力：{core_ability}
最终目标Bloom层级：{target_bloom}

{context_block}

【任务要求】
请设计一道题目，作为学习路径的**{next_stage_desc}**。
该题目的Bloom层级应该是：{next_bloom}

设计要求：
1. **认知进阶**：{progression_desc}
2. **连贯性**：{coherence_desc}
3. **目标导向**：始终围绕最终的教学目标和核心能力进行设计。
4. **格式规范**：请严格按照下方格式输出。

输出格式：
<thought>
(详细描述出题思路：如何体现{next_bloom}层级的要求？如何考察{concepts}？)
</thought>
<question>
(题目内容)
</question>
"""

path_evaluation_prompt = """
你是一位资深的课程设计专家。请评估以下数学学习路径的质量。

【教学目标】
知识点：{concepts}
核心能力：{core_ability}
目标Bloom层级：{target_bloom}

【学习路径】
{path_content}

【评估维度】
1. **认知连贯性 (Coherence)**：题目之间是否衔接自然？是否构成了循序渐进的阶梯？(0-10分)
2. **目标达成度 (Alignment)**：整条路径是否最终有效地达成了预定的教学目标和能力要求？(0-10分)
3. **层级准确性 (Level Accuracy)**：每道题是否符合其标称的Bloom层级？(0-10分)
4. **题目质量 (Quality)**：题目本身是否科学、严谨、有价值？(0-10分)

【输出要求】
请以JSON格式输出评估结果，包含各维度得分、总分（平均分）以及简短的评语。

输出格式示例：
```json
{{
    "coherence_score": 8.5,
    "alignment_score": 9.0,
    "level_accuracy_score": 8.0,
    "quality_score": 8.5,
    "total_score": 8.5,
    "comment": "路径设计合理，从基础概念入手逐渐过渡到综合应用，但在第三步的跨度略大。"
}}
```
"""

path_completion_prompt = """
你是一位数学老师。我们需要快速构建一条学习路径的剩余部分。

当前已有的路径节点：
{existing_path}

最终目标：
知识点：{concepts}
目标Bloom层级：{target_bloom}

请补充从当前层级到目标层级所需的剩余题目。
每道题目请简要给出 <thought> 和 <question>。
请确保层级逐步上升，直到达到目标层级。

输出格式：
Step N: [Bloom Level]
<thought>...</thought>
<question>...</question>

Step N+1: ...
"""

initial_node_prompt = """
你是一位数学教育专家。请为以下教学目标设计学习路径的第一步（基础题目）。

教学目标：
知识点：{concepts}
核心能力：{core_ability}
目标Bloom层级：{target_bloom}

第一步Bloom层级：{start_bloom} (通常为记忆或理解)

请设计一道符合该层级的题目，作为学习的起点。

输出格式：
<thought>
(出题思路)
</thought>
<question>
(题目内容)
</question>
"""
