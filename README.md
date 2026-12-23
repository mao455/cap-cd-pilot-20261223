# 四球机器人二球交接编程预试

同一款 Codex、相同历史证据与离线反馈权限下，比较能直接取得旧控制器和从空入口开始开发两种条件。**本轮只验证了离线接管发令，无法判断实际搬运效果。** 未进行新增仿真、盲验或第三球测试。

|条件|交付状态|源码|
|---|---|---|
|C · W57224a|完成三轮，首拍能发出合法命令|[冻结入口](snapshots/W57224a/3/task/entry.py) · [配置](snapshots/W57224a/3/task/config.json) · [控制器](snapshots/W57224a/3/task/module/controller.py)|
|D · W6b19b4|超过输出预算，自动保存的代码在规划时拒绝发令|[诊断快照](snapshots/W6b19b4/1/task/entry.py) · [配置](snapshots/W6b19b4/1/task/config.json)|

详见[中文报告](REPORT.md)、[技术中断记录](prereg/incident.md)、[离线分歧](audit/findings.md)和[历史版本](audit/versions.json)。

## 归档范围

- [预注册](prereg/design.md)、[预算锁](prereg/lock.json)、[任务材料](stage/MATERIAL.md)、[公共接口](stage/SPEC.md)及[投递差异](delivery/diff.json)。
- [作者快照](snapshots/)、[调用用量](audit/usage.json)、[机器回执](receipts/)、[各轮离线检查](audit/tests.csv)及 [D 停止后的诊断复算](audit/stopped_W6b19b4/)。
- [知识审计](audit/knowledge.md)、[隔离说明](audit/isolation.md)、[证据账本](audit/ledger.csv)、[同输入对照](audit/parity/compare.json)及[未执行配对表](pairs/pending.csv)。

本仓库为私有节选。原始录像与图像、关节轨迹、完整工具事件、会话内容、机器人资产及运行环境仅保存在实验机。报告中的本地引用已调整，部分审计说明提到的文件只存在于原始封存中。工具目录保存了部分实验过程代码，其中的模型调用和调度脚本需要独立授权与本机资源。请勿直接用其重派实验。

## 下载后核验

在仓库根目录使用 Python 3.10 或以上版本运行

```bash
python3 -B verify_archive.py
```

此命令只使用标准库，检查仓库文件、程序快照、公开接口及投递清单的摘要。完整物理实验和历史回放所需的原始数据未上传。原始预算锁保留在实验机冻结时的哈希，脱敏或未导出的文件见 [export.json](audit/export.json)。仓库内容的独立摘要见 [SHA256SUMS](SHA256SUMS)。
