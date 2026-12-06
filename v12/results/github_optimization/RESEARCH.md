# GitHub 技术筛选与本地接入

检索和源码核对日期为2026-12-02。筛选依据是本项目的实际故障：旧号循环、无法建立第二笔请求、额外或缺失参数、从头对话早停。先看维护中的官方实现、本地MLX可接入性和评测可解释性。

| 来源 | 核对版本 | 本项目采用或暂缓的部分 |
| --- | --- | --- |
| LLGuidance | 1.9.1，MIT，2026-11-18提交 | 采用逐token JSON schema和有限动作候选约束，直接使用官方MLX掩码。独立安装ARM64 wheel，原MLX环境版本一致。 |
| Outlines | 38a453c8，Apache-2.0，2026-11-25提交 | 核对MLXLM和LLGuidance接法，复用同一MLX模型对象；本地只接入所需LLGuidance包。 |
| LangGraph | a43e9586，MIT，2026-12-01提交 | 采用可信状态与条件路由思路，在两个请求建立前就维护用户范围。采用轻量本地实现，与原授权、事务衔接。 |
| τ-bench 2.0 | eb922f20，MIT，2026-12-01提交 | 借鉴数据库状态、动作与沟通分项评测；继续使用本项目冻结任务和确定性评分。 |
| Deep Agents | d41de374，MIT，2026-12-02提交 | 待办规划概念相关，完整子代理和文件工具会增加当前0.5B推理负担，本轮不引入。 |
| Agent Lightning | 6d7f2728，MIT，2026-11-26提交 | 官方训练链使用CUDA/verl/vLLM，当前M5的优化先走本地解码与编排。 |
| XGrammar | 0.2.9，Apache-2.0 | 已有MLX支持，但所查包还依赖Torch与TVM FFI，本轮选择依赖更小的LLGuidance。 |

[LLGuidance MLX kernel](https://github.com/guidance-ai/llguidance/blob/4b1bdd7eaab212dacdbcebcd71ad84d194dfc629/python/llguidance/mlx.py) · [Outlines MLXLM](https://github.com/dottxt-ai/outlines/blob/38a453c85ec108ab2e4e90c0323b94bebc386f06/src/outlines/models/mlxlm.py) · [LangGraph条件边](https://github.com/langchain-ai/langgraph/blob/a43e9586aea6886f0e447510c919e5befdc2f1eb/libs/langgraph/langgraph/graph/state.py) · [τ-bench环境评估](https://github.com/sierra-research/tau2-bench/blob/eb922f20204e3ed2e639699c87c6844f294d48e2/src/tau2/evaluator/evaluator_env.py) · [Deep Agents](https://github.com/langchain-ai/deepagents/tree/d41de374) · [Agent Lightning架构](https://github.com/microsoft/agent-lightning/blob/6d7f272806d0f210f6c98b32081adeccdeb343f7/README.md)

## 接入与风险检查

LLGuidance使用本机真实151936维logits，不使用tokenizer基础词表151643充当输出维度。每步matcher只消费生成后缀，记录实际原生提示token指纹。MLX预计算会让停止状态再遇到EOS，接入时检测并容纳这种合法停止前瞻，禁止停止后的其他token。失败的首次接入、源字节及原始输出在integration_failure.json留存，之后单独登记修正版本。

仅静态schema仍可能在80token预算内生成不完整的长编号。开发运行中这确实发生，因此将长度耗尽与语法无效分开解释。状态动作约束进一步依据原始对话生成有限候选，所列ID来自实际用户范围和可信工具回执，所有写候选先经原守卫。模型选择动作，原执行器实际调用。提高的是系统编排的任务可靠性，不据此宣称权重学到了新能力。

[固定依赖与wheel哈希](dependency.json) · [语法源码调查](research_constraints.json) · [工作流源码调查](research_workflow.json) · [开发后动作约束口径](PROTOCOL_ACTION_CONTRACT.md)
