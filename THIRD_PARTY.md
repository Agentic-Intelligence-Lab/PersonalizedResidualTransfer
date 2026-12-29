# Licensing, attribution and responsible use

The [MIT license](LICENSE) applies to the contributors' original PRT source, tests and documentation. It permits copying, modification and redistribution with the copyright and permission notice intact. This archive grants no rights in separately obtained data, model parameters, model outputs or third-party software. Use the license supplied with each asset. Keep input files, features, run directories and credentials outside any public release. Review usage restrictions before distributing trained adapters.

## Models

* The Qwen team lists Apache-2.0 for [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Preserve the [Apache license](https://www.apache.org/licenses/LICENSE-2.0) and relevant notices if redistributing covered materials.
* Built with Llama. The optional Meta Llama experiments use official [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) weights. Obtain access from Meta, accept the [3.2 agreement](https://www.llama.com/llama3_2/license/) or [3.1 agreement](https://www.llama.com/llama3_1/license/) and follow the corresponding acceptable use policy and applicable conditions on distributions and derivatives. Keep the snapshot's LICENSE and USE_POLICY.md. This archive contains neither Meta weights nor a license for downstream adapters.

## Data

Credit the original providers and the maintainers of each processed release. The [source manifest](prt/sources.json) and [conversion instructions](DATA.md) describe exactly which files were used.

| Source | Rights and scope |
| --- | --- |
| [Personalized Arena split](https://huggingface.co/datasets/MichaelR207/chatbot_arena_personalized_0125) | The [LMSYS Arena source card](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations) separates CC BY 4.0 prompts from CC BY-NC 4.0 outputs and points to model terms. Check the specific processed release as well. |
| [Personalized PRISM split](https://huggingface.co/datasets/MichaelR207/prism_personalized_0125) | Kirk et al., [PRISM Alignment](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment). The source card lists CC BY 4.0 for human text and CC BY-NC 4.0 for model responses. Respect access conditions for participant material. |
| [OpenAI Summarize from Feedback](https://huggingface.co/datasets/openai/summarize_from_feedback) | Stiennon et al., [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325). Use the comparisons configuration of the official dataset. The experiment uses Reddit posts, summaries and preferences. Obtain the files from the provider and check content and platform terms. |
| EnergyBridge contributors, [EnergyBridge-Pref](https://github.com/Agentic-Intelligence-Lab/EnergyBridge-Pref) (2026) | The release's LICENSE.md covers the contributed text, compilation and documentation under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Its reader and scorer have separate MIT terms. The PRT converter changes the schema, reconstructs the registered split and omits evaluation choices. Decisions are simulated. Human survey responses are not inputs to PRT. |

A separate redistribution grant for the two personalized conversions or all content in the Reddit comparisons could not be established from the available cards. No such grant is assumed. The archive supplies conversion and scoring code only. Do not infer consent to reidentify users, expose conversations, redistribute private preferences or profile people for consequential decisions.

## Software

The environment files specify dependencies obtained from their own distributors. They are not vendored. See [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [Tokenizers](https://github.com/huggingface/tokenizers), [SafeTensors](https://github.com/huggingface/safetensors), [NumPy](https://numpy.org/doc/stable/license.html), [Apache Arrow](https://github.com/apache/arrow/blob/main/LICENSE.txt), [Triton](https://github.com/triton-lang/triton), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention), [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) and [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/). Consult the license files and notices in each installed distribution for its exact release.
