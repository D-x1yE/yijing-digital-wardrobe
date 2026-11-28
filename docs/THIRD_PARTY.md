# 第三方来源

- LHM++：https://github.com/aigc3d/LHM-plusplus ，本仓库 vendor 目录保存本机使用的源码快照。保留 LICENSE、LICENSE_NVIDIA、LICENSE_WEIGHT；权重及人体资产不随附。
- FASHN VTON 1.5：https://github.com/fashn-AI/fashn-vton-1.5 ，独立下载，Apache-2.0；人体解析器及其他先验遵循各自许可。
- Qwen3.5-4B：https://huggingface.co/Qwen/Qwen3.5-4B ，当前量化权重来源 https://huggingface.co/unsloth/Qwen3.5-4B-GGUF 。
- CatV2TON：https://github.com/Zheng-Chong/CatV2TON ，CC BY-NC-SA 4.0，以仓库外独立副本使用，本机做过生成质量调参（改动见 CATV2TON_CHANGES.md）。其权重以及 DensePose、SCHP 资产遵循各自许可，不随本仓库分发。
- GaussianSplats3D 与 Three.js：demo/lib 中保存本地前端依赖及对应 LICENSE 文件。

本项目没有重新许可上游源码或模型，也不将本地生成效果视为原作者官方指标。其他实验模型的源码与权重不随本次主流程分发。
