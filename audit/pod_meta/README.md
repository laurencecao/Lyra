# pod 收尾元数据（/root，2026-12-06）

来源：5090 云 pod cpod-1ykoar1mtgrq-s1（ssh 25149），源目录 /root。
归档时间：2026-12-08（pod 释放前）。
归档位置：160:/data/home/laurence/lyra/_pod_meta/，本地副本 Lyra/audit/pod_meta/。

## 内容

| 文件 | 作用 |
|---|---|
| lyra-verify.sha256 | 预训练语料（train_ids/train_mask/val/tok/meta）的哈希清单 |
| lyra.logs.sha256 | 同一批数据集文件的另一份哈希清单（命名如此，内容不是日志） |
| setup_lyra.sh | pod 环境初始化脚本（venv、依赖、目录） |
| setup_lyra.log | 上述脚本的执行日志 |
| bench_5090.log | 5090 吞吐/显存基准原始输出；选中 batch 32 / selective 即出自这里 |
| pod_bash_history.txt | pod shell 历史（环境安装/查盘/查进程；无密钥） |
| pod_pip.conf | pod pip 镜像配置 |

## 刻意未归档

- /root/.comet.config：含 Comet API key（密钥），160 已有自己的 ~/.comet.config。
- /root/.ssh/id_rsa：pod 私钥，不归档、不复制。
- /root/lyra/.venv、/root/lyra/.git：已随 2026-12-08 的全量同步在 160 的 lyra/ 下，不属于本目录。
- /root/lyra 的训练数据/代码/日志/权重：已单独做过 59 文件 / 74.84 GB 的 sha256 核对。

## 校验

cd /data/home/laurence/lyra/_pod_meta && sha256sum -c SHA256SUMS
