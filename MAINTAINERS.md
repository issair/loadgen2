# Maintainers / 维护者

LoadGen 2.0 由**软通动力集团AI创新研究院**创建，并由该院团队作为开源项目持续维护。
本文件用于说明项目的创作主体、维护主体、维护者名单及各自职责范围。

## 1. 维护组织

| 项目 | 内容 |
|---|---|
| 维护主体 | 软通动力集团AI创新研究院 |
| 开源组织 | <https://github.com/issair>（组织主页：<https://www.isoftstone.com/>） |
| 代码仓库 | <https://github.com/issair/loadgen2> |
| 首次公开发布 | 2026-06-01（首个公开提交；版本号 v2.0.0） |
| 许可证 | Apache-2.0 |
| 版权归属 | Copyright © 2026 软通动力集团AI创新研究院 |
| 维护者联系邮箱 | dxlinj@isoftstone.com |

## 2. 维护者名单

| 姓名 | GitHub 账号 | 邮箱 | 角色 | 负责范围 |
|---|---|---|---|---|
| `林大兴` | [@dxlinj](https://github.com/dxlinj) | dxlinj@isoftstone.com | Lead Maintaine） | 整体架构、`loadgen2/` 核心、版本发布、对外接口 |

> **说明**
>
> 1. 当前维护者为 1 人，第二、第三维护者增补后将按第 5 节流程登记，并同步更新 `CODEOWNERS`。
> 2. 维护者真实姓名已登记于上表，用于与线下《维护主体及维护者证明材料》中的账号—社保信息对应。
> 3. 维护者真实姓名、工号、劳动合同及社保缴纳记录属于个人敏感信息，不在公开仓库披露，按评审要求线下提供。

## 3. 角色与职责

- **Lead Maintainer**：负责项目路线图、版本发布、最终技术决策，以及对外代表项目。
- **Maintainer**：负责所辖模块的代码审核与合并，处理 Issue / PR，参与版本发布。
- **Reviewer**：负责指定领域的代码评审与测试验证，不具备合并权限。

## 4. 决策与评审机制

1. 所有代码变更通过 Pull Request 提交并合并。维护团队仅 1 人期间暂不强制批准数，但须保留 PR 评审记录；维护者增补后恢复“至少 1 名 Maintainer 批准”。
2. `main` 分支受保护，禁止直接推送，禁止强制推送。
3. 重大架构调整、对外接口变更由 Lead Maintainer 发起 RFC Issue，公示不少于 5 个工作日。
4. 维护者之间出现分歧时，由 Lead Maintainer 决策，并在 Issue 中记录理由。

## 5. 维护者增补与退出

- **增补**：候选人需在近 6 个月内有 ≥5 次被合并的贡献，或持续参与评审；由现有 Maintainer 提名，Lead Maintainer 确认后在本文件登记。
- **退出**：连续 6 个月不活跃，或主动申请，由 Lead Maintainer 在本文件更新并同步 `CODEOWNERS`。

## 6. 发布与支持

- 版本号遵循 [Semantic Versioning](https://semver.org/)。
- 发布流程：更新 `CHANGELOG.md` → 打 `vX.Y.Z` tag → 在 GitHub Releases 发布说明与构建产物。
- 安全漏洞请勿公开提交 Issue，请发送邮件至维护者邮箱。

## 7. 变更记录

| 日期 | 变更内容 |
|---|---|
| 2026-12-06 | 创建本文件，登记维护组织与维护者名单；维护主体调整为软通动力集团AI创新研究院 |
