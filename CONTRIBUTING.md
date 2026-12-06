# Contributing to LoadGen 2.0 / 贡献指南

感谢参与 LoadGen 2.0。本文说明贡献流程、评审要求与发布约定，适用于所有 Issue 与 Pull Request。

## 1. 报告问题

- 使用 GitHub Issues 提交 Bug 或功能建议，并附上复现步骤、环境信息与日志。
- 安全漏洞请勿公开提交，请发送邮件至 `dxlinj@isoftstone.com`。

## 2. 提交代码

1. Fork 仓库并从 `main` 创建分支，分支名建议 `feat/<topic>`、`fix/<topic>`。
2. 提交信息使用英文，采用 Conventional Commits 风格，例如：
   - `feat(loadgen2): support Poisson inter-arrival for multi-turn traces`
   - `fix(glm-5.1): correct TTFT calculation on streamed responses`
3. 每个提交需包含 `Signed-off-by`（`git commit -s`），表示同意 [DCO](https://developercertificate.org/)。
4. 提交前确保构建与测试通过：
   ```bash
   cd loadgen2 && cmake -B build && cmake --build build
   ```

## 3. 评审与合并

- 所有变更通过 Pull Request 提交，由 `CODEOWNERS` 指定的维护者评审。
- 所有变更必须通过 PR 合并。维护团队仅 1 人期间，GitHub 暂不强制批准数，但须保留评审记录；维护者增补后恢复为至少 1 名 Maintainer 批准。
- 核心模块变更建议由另一名维护者或 Reviewer 复核。
- `main` 分支受保护：禁止直接推送与强制推送，必须通过 PR 且至少 1 名 Maintainer 批准后合并。
- 评审关注点：正确性、性能影响、向后兼容性、文档与测试覆盖。

## 4. 文档与测试

- 新增或修改对外行为时，请同步更新 `README.md` 与 `CHANGELOG.md`。
- 新增功能需附带可运行的测试或基准脚本。

## 5. 发布流程

由 Maintainer 执行：

1. 更新 `CHANGELOG.md`，确定版本号（SemVer）。
2. 打 tag：`git tag -a vX.Y.Z -m "vX.Y.Z"` 并推送。
3. 在 GitHub Releases 发布说明与构建产物。

## 6. 维护者

维护者名单、职责与增补流程见 [MAINTAINERS.md](MAINTAINERS.md)。
