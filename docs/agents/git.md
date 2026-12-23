# Git 工作流规范

在创建任何分支、提交或添加变更日志条目之前，必须依据本文件中的所有规则进行检查

## 分支命名规则

允许使用的字符：小写字母、数字、连字符 `-` 、下划线 `_` 和 `/` ，禁止使用空格和大写字母

除非另有指定，否则使用以下默认命名格式：

- feature/<description>：新增功能
- fix/<description>：修复 Bug
- docs/<description>：仅修改文档
- docs-<description>：仅修改文档（备选格式）
- refactor/<description>：代码重构
- <issue-number>-<description>：与 Issue 关联的变更
- <issue-number>-<description>-docs：与 Issue 关联的文档变更

不得使用长度为 40 个字符的十六进制字符串作为分支名称，因为这会与 Git 提交哈希产生冲突

## commit规范

### 标题（必填）

- 最多 72 个字符
- 以小写字母开头
- 末尾不得使用句号
- 禁止使用 Emoji
- 无特殊要求时，默认使用中文commit描述

### 正文（满足条件时必填）

当一次提交涉及至少 3 个文件，且变更行数达到或超过 30 行时，必须提供正文

如果包含正文：

- 正文与标题之间必须保留一个空行
- 每行最多 72 个字符，中文算1个
- 解释为什么进行这项变更，而不是描述变更做了什么

#### 工作项与合并请求引用

提及任何工作项（Issue、Epic、Task）或合并请求时，必须使用完整 URL，不得使用简短引用

- 正确：Resolves https://gitlab.com/gitlab-org/gitlab/-/work_items/123456
- 正确：Follow-up to https://gitlab.com/gitlab-org/gitlab/-/merge_requests/123456
- 错误：Resolves #123456
- 错误：Follow-up to !123456

该规则不仅适用于提交信息，也适用于合并请求的标题和描述

### 提交尾注（Commit Trailers）

不得在提交信息中添加 Co-Authored-By: 尾注。

### commit 名称规范

结构如下所示：

```
<类型>[可选 范围]: <描述>

[可选 正文]

[可选 脚注]
```

提交说明包含了下面的结构化元素，以向类库使用者表明其意图

1. fix: 类型 为 `fix` 的提交表示在代码库中修复了一个 bug（这和语义化版本中的 `PATCH` 相对应）
2. feat: 类型 为 `feat` 的提交表示在代码库中新增了一个功能（这和语义化版本中的 `MINOR` 相对应）
3. BREAKING CHANGE: 在脚注中包含 `BREAKING CHANGE`: 或 <类型>(范围) 后面有一个 ! 的提交，表示引入了破坏性 API 变更（这和语义化版本中的 MAJOR 相对应）。 破坏性变更可以是任意 类型 提交的一部分
4. 除 fix: 和 feat: 之外，也可以使用其它提交 类型 ，例如 `@commitlint/config-conventional`（基于 Angular 约定）中推荐的 `build:`、`chore:`、 `ci:`、`docs:`、`style:`、`refactor:`、`perf:`、`test:`，等等
    - build: 用于修改项目构建系统，例如修改依赖库、外部接口或者升级 Node 版本等
    - chore: 用于对非业务性代码进行修改，例如修改构建流程或者工具配置等
    - ci: 用于修改持续集成流程，例如修改 Travis、Jenkins 等工作流配置
    - docs: 用于修改文档，例如修改 README 文件、API 文档等
    - style: 用于修改代码的样式，例如调整缩进、空格、空行等
    - refactor: 用于重构代码，例如修改代码结构、变量名、函数名等但不修改功能逻辑
    - perf: 用于优化性能，例如提升代码的性能、减少内存占用等
    - test: 用于修改测试用例，例如添加、删除、修改代码的测试用例等
5. 脚注中除了 `BREAKING CHANGE: <description>` ，其它条目应该采用类似 git trailer format 这样的惯例

其它提交类型在约定式提交规范中并没有强制限制，并且在语义化版本中没有隐式影响（除非它们包含 BREAKING CHANGE）。 可以为提交类型添加一个围在圆括号内的范围，以为其提供额外的上下文信息。例如 `feat(parser): adds ability to parse arrays`
