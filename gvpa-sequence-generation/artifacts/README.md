# 科研产物与模型安全边界

`manifest.json`登记本轮开始时已发布的checkpoint、NPZ和大于5MiB的文件：路径、原始大小、SHA256及可找到的协议／日志入口。登记时的Git基线是`d3c8fbe`，不是声称所有模型都在这个提交下训练。实际训练来源应继续查看对应实验的protocol、design、training_metadata和checkpoint配置。

已有产物保留原始字节，支持课程复现；本轮没有把图片、NPZ或FASTA整体加入`.gitignore`。原Git历史不会因删除缓存而明显变小。今后新增大权重可使用团队批准的Release／LFS／对象存储，但必须先建立下载、校验和离线复现路径，不要直接删除历史实验的输入。

```bash
# 仓库根目录：只核对，不更新清单
python scripts/inventory_artifacts.py

# 还检查所有登记权重能否受限加载，需要安装PyTorch
python scripts/inventory_artifacts.py --load-checkpoints
```

生产代码统一使用`src.checkpoints.load_checkpoint`：

- 始终`weights_only=True`，不自动降级到任意pickle加载。
- 仓库内登记权重先核对SHA256，再解码同一份字节。
- 新训练输出和外部checkpoint同样受限加载，但未登记文件不能宣称已有来源认证。
- SHA256只检查完整性，并不证明发布者可信或模型具有真实功能。不会自动为不受信任文件添加pickle全局白名单。
- 原参数结构和权重文件不变，历史实验结果没有被重新计算。

**受限加载不等于安全沙箱。** PyTorch官方披露：即使`weights_only=True`，旧版仍可能被恶意文件利用。[CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)影响≤2.5.1；[CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p)影响≤2.9.1，修复版本为≥2.10.0。本轮CI采用2.10.0；旧科研环境加载时明确告警，仅用于可信的本组冻结权重。不要把通过一个恶意pickle单测理解成抵御所有恶意模型；SHA256也不是签名，不是来源认证。未知来源模型不应直接载入，升级依赖也不免除来源审查。

`source_compatibility.json`用于保留“已审阅的新代码”和“产生历史结果的旧代码”的区别。科学回归仍校验所有输入和检查点；仅允许登记的Python源码哈希对通过历史Git对象核验。当前源码任意改动、历史哈希不匹配或数据变化都会失败。CI只读取并验证清单，永不自动更新它。

`scripts/inventory_artifacts.py --write`是维护命令，必须审阅Git diff后才可接受；不得用它把未知来源的产物、模型设计变化或损坏文件自动认定为可信。
