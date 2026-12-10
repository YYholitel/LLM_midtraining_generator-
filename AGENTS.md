# 项目更新与上传

- 每次完成代码、配置、数据清单或文档更新后，检查差异、运行适用的验证，并提交推送到 [主仓库](https://github.com/YYholitel/LLM_midtraining_generator-)。
- 只暂存本次更新的文件。运行 `python scripts/git_sync.py "本次改动摘要" --details "具体改动和验证结果"`。脚本会在提交标题及 `CHANGELOG.md` 写入同一个北京时间戳，并核对远端 SHA。
- 凭据、模型权重（`*.safetensors`）、缓存以及不相关的改动留在本地。推送成功后报告提交链接、北京时间和更新摘要。
