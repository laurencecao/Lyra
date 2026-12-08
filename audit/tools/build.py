
# -*- coding: utf-8 -*-
"""Build the Lyra audit dataset from the frozen Comet dumps."""
import os, re, json, gzip, math, glob
from collections import defaultdict, OrderedDict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # audit/
RAW = os.path.join(ROOT, "raw")

RUNS = {
    "pretrain": dict(
        comet=os.path.join(RAW, "comet_pretrain.json.gz"),
        log=os.path.join(RAW, "logs", "train.log"),
        data=os.path.join(ROOT, "pretrain", "data"),
        exp="a32d85842e914404b92c369d63a85f80",
        samples=os.path.join(RAW, "samples_pretrain"),
        total_steps=194396, tokens_per_step=32768,
    ),
    "sft": dict(
        comet=os.path.join(RAW, "comet_sft.json.gz"),
        log=os.path.join(RAW, "logs", "sft-1207-1853.log"),
        data=os.path.join(ROOT, "sft", "data"),
        exp="75e55f773c38496bbec1375e4b9bd619",
        samples=os.path.join(RAW, "samples_sft"),
        total_steps=8883, tokens_per_step=8192,
    ),
}

# ---------------------------------------------------------------- architecture
D = 1024
VOCAB = 16384
HID = 2816
BLOCK = 1024
LAYERS = 24
SHAPES = {
    "wte": (VOCAB, D), "wpe": (BLOCK, D), "ln_f": (D,),
}
for i in range(LAYERS):
    b = "b%d." % i
    SHAPES[b + "ln1"] = (D,)
    SHAPES[b + "ln2"] = (D,)
    SHAPES[b + "attn.qkv"] = (3 * D, D)
    SHAPES[b + "attn.proj"] = (D, D)
    SHAPES[b + "attn.q_norm"] = (D // 16,)
    SHAPES[b + "attn.k_norm"] = (D // 16,)
    SHAPES[b + "mlp.w1"] = (HID, D)
    SHAPES[b + "mlp.w2"] = (HID, D)
    SHAPES[b + "mlp.w3"] = (D, HID)

ROLE = {
    "wte": ("C-embed", "词嵌入（与 lm_head 共享）", "输入 token 的查表矩阵；因权重绑定，同时是输出头"),
    "wpe": ("C-embed", "位置嵌入", "1024 个位置的查表矩阵"),
    "ln_f": ("C-embed", "最终 RMSNorm 增益", "把残差流缩放到 logits 前；与 wte 的收缩形成补偿"),
    "ln1": ("D-norm", "注意力子层前归一化增益", "每个 block 的 pre-attention RMSNorm 可学习增益"),
    "ln2": ("D-norm", "MLP 子层前归一化增益", "每个 block 的 pre-MLP RMSNorm 可学习增益"),
    "qkv": ("E-attn", "QKV 投影", "1024→3072 的融合投影，切成 Q/K/V"),
    "proj": ("E-attn", "注意力输出投影", "把 16 个头的输出拼回 1024 维"),
    "q_norm": ("E-attn", "Q 的 per-head RMSNorm 增益", "64 维（每头），稳定 attention logits"),
    "k_norm": ("E-attn", "K 的 per-head RMSNorm 增益", "64 维（每头），与 q_norm 对称"),
    "w1": ("F-mlp", "SwiGLU 门控投影", "1024→2816，过 SiLU 后与 w2 相乘"),
    "w2": ("F-mlp", "SwiGLU 上投影", "1024→2816，与门控逐元素相乘"),
    "w3": ("F-mlp", "SwiGLU 下投影", "2816→1024，回到残差流"),
}

CORE_GROUPS = {
    # pretrain
    "loss": "A-objective", "loss_ema": "A-objective", "ppl": "A-objective",
    "val_loss": "A-objective", "val_ppl": "A-objective", "val_gap": "A-objective",
    "best_val": "A-objective", "eval_ms": "A-objective",
    "lr": "B-optim", "lr_frac": "B-optim", "grad_norm": "B-optim",
    "grad_norm_layers": "B-optim",
    "tokens": "G-progress", "epoch": "G-progress",
    "tok_per_s": "H-throughput", "tok_per_s_inst": "H-throughput",
    "step_s": "H-throughput", "data_ms": "H-throughput",
    "vram_gb": "I-memory", "vram_frac": "I-memory", "vram_live": "I-memory",
    "vram_reserved": "I-memory", "vram_peak": "I-memory",
    "final_step": "K-final", "wall_h": "K-final", "process duration": "J-system",
    # sft extras
    "val_base": "A-objective", "val_delta": "A-objective", "val_final": "A-objective",
    "best_step": "A-objective", "improved": "A-objective", "eval_batches": "A-objective",
    "eval_examples": "A-objective", "eval_sup_tokens": "A-objective",
    "sup_tokens": "G-progress", "examples": "G-progress", "progress": "G-progress",
    "epochs_done": "K-final",
    "valid_tok_per_s": "H-throughput", "sup_tok_per_s": "H-throughput",
    "examples_per_s": "H-throughput",
    "batch_width": "G-data", "batch_rows": "G-data", "pad_frac": "G-data",
    "sup_frac": "G-data",
    "val_examples": "A-objective", "val_tokens": "A-objective",
}

CORE_DEF = {
    # name: (owner, formula, not_equal, normal shape, abnormal shape)
    "loss": ("目标函数（整模型）", "窗口内 Σ(microbatch mean-CE)/(nwin·accum)，train.py:877-907",
             "不是 comet_every=100 步的均值（窗口是 log_every=20 步）；也不是单步瞬时值",
             "三段式下跌：warmup 后快速降，随后 power-law，lr 衰减段再收一段",
             "发散/NaN/平台过早/台阶式跳变（数据或 lr 事故）"),
    "loss_ema": ("目标函数（整模型）", "0.9·EMA(窗口 loss)，train.py:910", "不是 val；不含 eval 点",
                 "比 loss 平滑，滞后约 10 个窗口", "持续上翘而 loss 未动 ⇒ 趋势项报警"),
    "ppl": ("目标函数（整模型）", "exp(min(loss,20))，train.py:944", "不是 val_ppl；分母是训练窗口 token",
            "与 loss 同形，数值被指数放大", ">e^20 被截断 ⇒ 说明 loss 已爆炸"),
    "val_loss": ("目标函数（固定验证集）", "8 个固定窗口的 masked/全 token 加权 CE，train.py:829-843",
                 "不是训练 loss；也不是随机窗口（starts 固定 seed=1234）",
                 "平滑下降、斜率逐渐变小、尾部走平", "回升超过噪声、或与 train 剪刀差扩大 ⇒ 过拟合/数据泄漏"),
    "val_ppl": ("目标函数（固定验证集）", "exp(min(val_loss,20))，train.py:933", "不是 train ppl",
                "与 val_loss 同形", "同 val_loss"),
    "best_val": ("目标函数（固定验证集）", "cummin(val_loss)，train.py:925-926", "不是当前 val；只在创新低时变",
                 "阶梯下降，平台段水平", "长期不更新 ⇒ 学习停滞；与 val_loss 末点不一致 ⇒ 导出截断"),
    "val_gap": ("目标函数（泛化）", "val_loss − 当前窗口 train loss，train.py:934", "不是泛化误差的绝对值（验证集分布不同）",
                "先负后正、缓慢扩大，尾部 <0.1 nats", "快速扩大 + train 继续降 ⇒ 过拟合；突然变负很多 ⇒ 验证集过易/泄漏"),
    "eval_ms": ("评估管线（环境）", "一次 eval 的墙钟：8 批前向 + 2 次 checkpoint 落盘 + 120 token 采样，train.py:923-935",
                "不是纯前向延迟；含落盘与采样", "数秒级、随 step 缓增（checkpoint 变大）", "突增 ⇒ 磁盘/采样/编译问题"),
    "lr": ("优化器（超参调度）", "线性 warmup 到峰值，再 cosine 到 10%，train.py:489-493", "不是自适应 lr；所有参数共用",
           "warmup 线性上升，之后单调下降", "中段抬升/不降 ⇒ 调度 bug；末段不到 min_lr ⇒ 步数算错"),
    "lr_frac": ("优化器（超参调度）", "lr / 峰值 lr，train.py:945", "不是绝对步长", "1.0 平台后降到 0.1", "同 lr"),
    "grad_norm": ("优化器（全局梯度）", "clip_grad_norm_(params,1.0) 的返回值，裁剪前全局 L2，train.py:893",
                  "不是逐层范数之和；被 wte 的平方和主导；是窗口最后一步而不是窗口均值",
                  "warmup 期高，随后降到 0.3 左右，lr 衰减段缓升；偶发尖峰 <2", "持续 >1（长期被裁剪）⇒ 不稳；突然 10× ⇒ 坏 batch/数值问题"),
    "grad_norm_layers": ("优化器（逐层梯度分布）", "219 个张量 L2 的 3D 直方图，train.py:955", "不是逐层曲线；是分布快照",
                         "单峰、随训练变窄", "双峰/长尾 ⇒ 某类张量离群"),
    "tokens": ("数据管线（预算）", "step × batch × accum × block = step×32768，train.py:949", "不是唯一 token；重复 epoch 会重复计",
               "严格线性", "斜率变化 ⇒ batch/accum 被改"),
    "epoch": ("数据管线（预算）", "tokens / train_tokens，train.py:950", "不是优化 epoch（按样本）；是 token 占比",
              "线性 0→1", ">1 ⇒ 多轮"),
    "tok_per_s": ("硬件/吞吐", "窗口瞬时吞吐的 0.9-EMA，train.py:902-903", "不是单步速度；含数据等待",
                  "warmup 后平台，±2%", "台阶下降 ⇒ 热降频/换卡/数据变慢"),
    "tok_per_s_inst": ("硬件/吞吐", "nwin·32768/dt，窗口瞬时值", "不是 EMA；抖动大", "围绕平台抖动",
                       "与 EMA 背离 ⇒ 窗口边界/暂停"),
    "step_s": ("硬件/吞吐", "窗口墙钟 / 窗口步数，train.py:908", "不是纯计算时间；含 data_ms 与 eval 分摊",
               "平台 ~0.51 s", "上升 ⇒ 变慢"),
    "data_ms": ("数据管线（等待）", "1000·等待 loader 的秒数 / 窗口步数，train.py:909", "不是数据加载总时间；只是 host 等待",
                "<2 ms，占步时 <0.4%", ">20 ms ⇒ 数据管线成瓶颈"),
    "vram_gb": ("显存（设备级）", "(total−free)/1e9，train.py:917", "不是本进程用量；含其他租户",
                "平台；5090 上 26–27 GB", "持续上升 ⇒ 泄漏/碎片"),
    "vram_frac": ("显存（设备级）", "vram_gb / 总显存，train.py:952", "不是本进程占比", "平台 ~0.80", "同上"),
    "vram_live": ("显存（本进程活跃）", "torch.cuda.memory_allocated()/1e9，train.py:918", "不是 reserved；不含缓存池",
                  "平台或随窗口轻微锯齿", "单调上升 ⇒ 张量泄漏"),
    "vram_reserved": ("显存（本进程缓存池）", "torch.cuda.memory_reserved()/1e9，train.py:919", "不是 live；是 allocator 持有量",
                      "≥live，平台", "远大于 live 且不回落 ⇒ 碎片"),
    "vram_peak": ("显存（峰值）", "torch.cuda.max_memory_allocated()/1e9，train.py:920", "不是稳态需求；是启动/编译峰值",
                  "启动后恒定", "持续抬升 ⇒ 某步分配更大"),
    "wall_h": ("收尾（元数据）", "(now−t_start)/3600，train.py:969", "不是 GPU 时间", "单调", "—"),
    "final_step": ("收尾（元数据）", "循环结束时的 step", "不是 max_steps（可能提前/延后）", "=194396 / 8883", "不等 ⇒ 中断"),
    "process duration": ("系统（Comet agent）", "进程墙钟，Comet 自动采集", "不是训练循环时间", "≈ wall_h", "—"),
    "val_base": ("目标函数（SFT 基线）", "开训前 base checkpoint 在同一批固定验证 batch 上的 masked CE，instruct.py:747",
                 "不是 pretrain 的 val_loss（mask 与数据不同）", "常数 2.29596", "缺失 ⇒ 无法判 SFT 是否有效"),
    "val_delta": ("目标函数（SFT 相对基线）", "val_loss − val_base，instruct.py:900", "不是相对 best 的变化",
                  "开训即负，随后继续下探；过拟合后回升", "转正 ⇒ SFT 把模型训坏"),
    "improved": ("目标函数（SFT 选点）", "1 if val_loss < best else 0，instruct.py:886-906", "不是“本步 loss 下降”",
                 "前段密集 1，后段全 0", "长期 0 而 val 仍降 ⇒ 比较逻辑错"),
    "best_step": ("目标函数（SFT 选点）", "best 更新时的 step，instruct.py:888", "不是当前 step", "一个台阶值",
                  "与 best_val 的 argmin 不一致 ⇒ 选点错"),
    "sup_tokens": ("数据管线（SFT 监督量）", "累计被 mask=1 的 token，instruct.py:796", "不是总 token；只是 assistant 部分",
                   "线性，斜率 = sup_frac×8192", "斜率突变 ⇒ 桶混合变了"),
    "examples": ("数据管线（SFT 样本量）", "累计样本行数，instruct.py:804", "不是 token", "线性", "—"),
    "progress": ("数据管线（SFT 进度）", "step/total，instruct.py:859", "不是 epoch", "0→1 线性", "—"),
    "loss_by_bucket_128": ("目标函数（按长度桶）", "该桶内 microbatch masked CE 的窗口均值，instruct.py:870-872", "不是全局 loss；桶混合会拉动全局",
                           "各桶单独下降", "某桶不降/上升 ⇒ 该长度段学不动"),
    "batch_width": ("数据管线（SFT 批几何）", "当前窗口最后一个桶的宽度，instruct.py:863", "不是平均桶宽", "在 6 个桶间跳",
                    "固定不变 ⇒ 分桶失效"),
    "batch_rows": ("数据管线（SFT 批几何）", "当前窗口最后一个桶的行数", "不是全局 batch", "随宽度反比变化", "—"),
    "pad_frac": ("数据管线（SFT 批几何）", "1 − 有效 token/槽位，instruct.py:864", "不是语料 padding 比例；是批几何",
                 "随桶宽变化，0–0.5", "持续 >0.5 ⇒ 分桶/打包差"),
    "sup_frac": ("数据管线（SFT 批几何）", "被监督 token/槽位，instruct.py:865", "不是语料 assistant 占比（那是按 token 全局）",
                 "0.3–0.6 波动", "接近 0 ⇒ mask 坏"),
}
for w in (128, 256, 384, 512, 768, 1024):
    CORE_GROUPS["loss_by_bucket_%d" % w] = "A-objective"
    CORE_DEF["loss_by_bucket_%d" % w] = CORE_DEF["loss_by_bucket_128"]
    CORE_GROUPS["bucket_%d" % w] = "G-data"

SYS_DEF = ("系统（Comet agent 自动采集，非模型）",
           "Comet 后台按 system_metric_interval 采样，与 trainer 无关",
           "不是训练循环里的读数；采样时刻与 step 不对齐",
           "平台/周期波动；GPU 利用率接近 100%，温度 <85°C，功耗贴 TDP",
           "降频（温度/功耗墙）、利用率掉、内存/网络异常")

GROUPS = OrderedDict([
    ("A-objective", ("A · 目标函数与验证", "回答“学得怎么样”。不属于任何单个张量，是整模型输出与固定验证集的函数。")),
    ("B-optim", ("B · 优化器与全局梯度", "回答“为什么这样学”。lr 给步长，grad_norm 给地形；全局量会被共享词表绑架。")),
    ("C-embed", ("C · 词嵌入 / 位置嵌入 / 输出头", "wte（与 lm_head 共享）、wpe、ln_f。参数占 5.5%，但梯度占比远超此数。")),
    ("D-norm", ("D · Block 内的 RMSNorm 增益（ln1 / ln2）", "每个 block 两个 1024 维增益；不衰减（wd=0），直接缩放子层输入。")),
    ("E-attn", ("E · Attention 支路（qkv / proj / q_norm / k_norm）", "24 层 × 4 个张量；QK-Norm 只有 64 维，不能与矩阵比 L2。")),
    ("F-mlp", ("F · SwiGLU MLP 支路（w1 / w2 / w3）", "24 层 × 3 个 2.88M 矩阵；占模型参数 63.6%，是容量的主体。")),
    ("G-progress", ("G · 进度与预算", "把 step 翻译成 token / epoch，判断“预算花到哪”。")),
    ("G-data", ("G · 数据与批几何（SFT）", "长度桶、padding、监督比例；解释 loss 的混合效应。")),
    ("H-throughput", ("H · 吞吐与数据管线", "回答“机器有没有白等”。tok/s、step_s、data_ms。")),
    ("I-memory", ("I · 显存", "设备级 / 本进程 / 缓存池 / 峰值，四者必须一起读。")),
    ("J-system", ("J · 系统指标（Comet agent）", "GPU 利用率/温度/功耗、CPU、RAM、网络。非模型，只用于排除环境因素。")),
    ("K-final", ("K · 收尾与元数据", "final_step / wall_h / epochs_done 等单点值。")),
])


def load_comet(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)["metrics"]
    out = defaultdict(dict)
    for m in d:
        st = m.get("step")
        if st is None:
            continue
        try:
            v = float(m["metricValue"])
        except (TypeError, ValueError):
            continue
        out[m["metricName"]][int(st)] = v
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def load_constants(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)["metrics"]
    out = {}
    for m in d:
        if m.get("step") is not None:
            continue
        try:
            out[m["metricName"]] = float(m["metricValue"])
        except (TypeError, ValueError):
            pass
    return out

def classify(name):
    if name.startswith("grad_norm_by_layer_"):
        return "grad", name[len("grad_norm_by_layer_"):]
    if name.startswith("weight_norm_by_layer_"):
        return "weight", name[len("weight_norm_by_layer_"):]
    return "core", name


def tensor_meta(t):
    if t in ("wte", "wpe", "ln_f"):
        kind = "wte" if t == "wte" else ("wpe" if t == "wpe" else "ln_f")
        layer = -1
    else:
        m = re.match(r"b(\d+)\.(.+)$", t)
        layer = int(m.group(1)); kind = m.group(2)
    short_kind = kind.split(".")[-1]
    g, short, role = ROLE[short_kind]
    return dict(tensor=t, layer=layer, kind=short_kind, group=g, role=role,
                numel=int(np.prod(SHAPES[t])), shape="×".join(str(x) for x in SHAPES[t]))


def at(series, step):
    ks = sorted(series)
    if not ks:
        return None, None
    import bisect
    i = bisect.bisect_right(ks, step) - 1
    if i < 0:
        i = 0
    return ks[i], series[ks[i]]


def near(series, step):
    ks = sorted(series)
    if not ks:
        return None, None
    import bisect
    i = bisect.bisect_left(ks, step)
    cand = [j for j in (i - 1, i) if 0 <= j < len(ks)]
    j = min(cand, key=lambda j: abs(ks[j] - step))
    return ks[j], series[ks[j]]


def summarize(vals_steps):
    steps = sorted(vals_steps)
    if not steps:
        return None
    v = np.array([vals_steps[s] for s in steps], dtype=float)
    x = np.array(steps, dtype=float)
    n = len(v)
    imin, imax = int(np.argmin(v)), int(np.argmax(v))
    d = dict(n=n, step0=int(steps[0]), step1=int(steps[-1]),
             v0=float(v[0]), v1=float(v[-1]),
             vmin=float(v[imin]), vmin_step=int(steps[imin]),
             vmax=float(v[imax]), vmax_step=int(steps[imax]),
             mean=float(v.mean()), std=float(v.std()),
             p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
             delta=float(v[-1] - v[0]),
             pct=(float(v[-1] / v[0] - 1) if v[0] != 0 else None))
    if n >= 3 and steps[-1] > steps[0]:
        # slope in units per 10k steps
        k = np.polyfit(x, v, 1)[0] * 10000
        d["slope_10k"] = float(k)
        d["mono_frac"] = float(np.mean(np.diff(v) >= 0))
    else:
        d["slope_10k"] = None; d["mono_frac"] = None
    return d


def phase_means(series, edges):
    out = []
    for a, b in zip(edges, edges[1:]):
        vs = [v for s, v in series.items() if a <= s < b]
        if vs:
            out.append(dict(lo=a, hi=b, n=len(vs), mean=float(np.mean(vs)),
                            first=float(vs[0]), last=float(vs[-1]),
                            min=float(min(vs)), max=float(max(vs))))
    return out


def parse_log(path, run):
    rows = []
    if run == "pretrain":
        pat = re.compile(r"^step (\d+)/\d+ loss ([\d.]+) ([\d.]+)k tok/s vram ([\d.]+)GB device \(([\d.]+) live, ([\d.]+) peak\)")
        for line in open(path, errors="ignore"):
            m = pat.match(line.strip())
            if m:
                rows.append(dict(step=int(m.group(1)), loss=float(m.group(2)),
                                 tok_per_s=float(m.group(3)) * 1000,
                                 vram_gb=float(m.group(4)), vram_live=float(m.group(5)),
                                 vram_peak=float(m.group(6))))
    else:
        pat = re.compile(r"^step (\d+)/\d+ loss ([\d.]+) val (nan|[\d.]+) lr ([\d.eE+-]+) vram ([\d.]+)GB")
        for line in open(path, errors="ignore"):
            m = pat.match(line.strip())
            if m:
                rows.append(dict(step=int(m.group(1)), loss=float(m.group(2)),
                                 val=(None if m.group(3) == "nan" else float(m.group(3))),
                                 lr=float(m.group(4)), vram_gb=float(m.group(5))))
    return rows


def parse_samples(run, data_dir):
    assets = json.load(open(os.path.join(data_dir, "assets.json")))
    if isinstance(assets, dict):
        assets = assets.get("assets", [])
    out = []
    for a in assets:
        fn = a["fileName"]
        p = os.path.join(RUNS[run]["samples"], fn)
        if not os.path.exists(p):
            continue
        body = open(p, errors="ignore").read()
        step = a.get("step")
        rec = dict(step=step, file=fn, chars=len(body), body=body)
        if body.startswith("vocab "):
            rec["kind"] = "corpus_preview"
        elif "PROMPT:" in body:
            rec["kind"] = "probe"
        else:
            rec["kind"] = "continuation"
        words = re.findall(r"\S+", body)
        rec["words"] = len(words)
        tri = [tuple(words[i:i+3]) for i in range(max(0, len(words)-2))]
        rec["distinct3"] = (len(set(tri)) / len(tri)) if tri else None
        # longest run of a repeated 12-token window
        if len(words) >= 12:
            from collections import Counter
            c = Counter(tuple(words[i:i+12]) for i in range(len(words)-11))
            rec["max_dup12"] = max(c.values())
        else:
            rec["max_dup12"] = None
        out.append(rec)
    out.sort(key=lambda r: (r["step"] is None, r["step"]))
    return out


def main():
    for run, cfg in RUNS.items():
        os.makedirs(cfg["data"], exist_ok=True)
        M = load_comet(cfg["comet"])
        CONST = load_constants(cfg["comet"])
        total = cfg["total_steps"]
        edges = ([0, 2000, 20000, 100000, 192000, total + 1] if run == "pretrain"
                 else [0, 266, 1000, 2800, 5000, total + 1])
        # ---- compact series
        gz = os.path.join(cfg["data"], "series.json.gz")
        with gzip.open(gz, "wt") as f:
            json.dump({"run": run, "experiment": cfg["exp"], "total_steps": total,
                       "edges": edges,
                       "series": {k: [[s, v] for s, v in vv.items()] for k, vv in M.items()}}, f)
        # ---- inventory
        inv = []
        for name, val in sorted(CONST.items()):
            if name in M:
                continue
            inv.append(dict(metric=name, kind="core", tensor="", layer="", group="J-system",
                            owner=SYS_DEF[0], formula=SYS_DEF[1], not_equal=SYS_DEF[2],
                            normal=SYS_DEF[3], abnormal=SYS_DEF[4], unit="",
                            points=0, step0="", step1="", v0=val, v1=val, vmin=val, vmin_step="",
                            vmax=val, vmax_step="", mean=val, std=0.0, delta=0.0, pct=0.0,
                            slope_10k=None, mono_frac=None))
        for name in sorted(M):
            kind, tensor = classify(name)
            s = summarize(M[name])
            if s is None:
                continue
            if kind == "core":
                group = CORE_GROUPS.get(name)
                if group is None:
                    group = "J-system" if name.startswith("sys.") else "A-objective"
                d = CORE_DEF.get(name)
                if d is None and name.startswith("sys."):
                    d = SYS_DEF
                owner, formula, neq, normal, abnormal = d if d else ("—", "—", "—", "—", "—")
                row = dict(metric=name, kind="core", tensor="", layer="", group=group,
                           owner=owner, formula=formula, not_equal=neq,
                           normal=normal, abnormal=abnormal,
                           unit="", points=s["n"], step0=s["step0"], step1=s["step1"],
                           v0=s["v0"], v1=s["v1"], vmin=s["vmin"], vmin_step=s["vmin_step"],
                           vmax=s["vmax"], vmax_step=s["vmax_step"], mean=s["mean"],
                           std=s["std"], delta=s["delta"], pct=s["pct"],
                           slope_10k=s["slope_10k"], mono_frac=s["mono_frac"])
            else:
                tm = tensor_meta(tensor)
                d = CORE_DEF.get(tensor, ("—", "—", "—", "—", "—"))
                row = dict(metric=name, kind=kind, tensor=tensor, layer=tm["layer"],
                           group=tm["group"], owner=tm["role"], formula="张量 L2 范数（train.py:508-524）",
                           not_equal="不是 RMS；跨类型不可直接比 L2", normal="见分节", abnormal="见分节",
                           unit="", points=s["n"], step0=s["step0"], step1=s["step1"],
                           v0=s["v0"], v1=s["v1"], vmin=s["vmin"], vmin_step=s["vmin_step"],
                           vmax=s["vmax"], vmax_step=s["vmax_step"], mean=s["mean"],
                           std=s["std"], delta=s["delta"], pct=s["pct"],
                           slope_10k=s["slope_10k"], mono_frac=s["mono_frac"])
            inv.append(row)
        import csv
        with open(os.path.join(cfg["data"], "inventory.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(inv[0].keys()))
            w.writeheader(); w.writerows(inv)
        # ---- layers table + gradient decomposition
        tensors = sorted(SHAPES)
        rows = []
        for t in tensors:
            tm = tensor_meta(t)
            gw = "grad_norm_by_layer_" + t
            ww = "weight_norm_by_layer_" + t
            g = summarize(M.get(gw, {}))
            wt = summarize(M.get(ww, {}))
            row = dict(tensor=t, layer=tm["layer"], kind=tm["kind"], group=tm["group"],
                       role=tm["role"], shape=tm["shape"], numel=tm["numel"],
                       grad_n=g["n"] if g else 0, grad_first=g["v0"] if g else None,
                       grad_last=g["v1"] if g else None, grad_min=g["vmin"] if g else None,
                       grad_max=g["vmax"] if g else None, grad_max_step=g["vmax_step"] if g else None,
                       grad_mean=g["mean"] if g else None,
                       weight_n=wt["n"] if wt else 0, weight_first=wt["v0"] if wt else None,
                       weight_last=wt["v1"] if wt else None, weight_min=wt["vmin"] if wt else None,
                       weight_max=wt["vmax"] if wt else None, weight_max_step=wt["vmax_step"] if wt else None,
                       l2_rms_last=(g["v1"] / math.sqrt(tm["numel"])) if g else None)
            rows.append(row)
        with open(os.path.join(cfg["data"], "layers.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        # ---- phase stats for core
        phases = {}
        for name in M:
            if classify(name)[0] == "core":
                phases[name] = phase_means(M[name], edges)
        # ---- gradient decomposition at checkpoints
        dec = []
        probe_steps = ([200, 2000, 20000, 50000, 93400, 150000, 194396] if run == "pretrain"
                       else [50, 1000, 2800, 5000, 8883])
        for st in probe_steps:
            parts = {}
            for t in tensors:
                k, v = near(M.get("grad_norm_by_layer_" + t, {}), st)
                if k is not None:
                    parts[t] = v * v
            tot = sum(parts.values())
            if tot <= 0:
                continue
            by_group = defaultdict(float)
            for t, v in parts.items():
                by_group[tensor_meta(t)["group"]] += v
            gk, gv = near(M["grad_norm"], st) if "grad_norm" in M else (None, None)
            dec.append(dict(step=st, total_sq=tot, sqrt_total=math.sqrt(tot),
                            global_grad=gv, global_grad_step=gk,
                            share={g: v / tot for g, v in by_group.items()},
                            top=sorted(((t, v / tot) for t, v in parts.items()), key=lambda x: -x[1])[:8]))
        # identity: sqrt sum vs global at aligned steps
        ident = {}
        if "grad_norm" in M:
            common = []
            gsteps = set(M["grad_norm"])
            for st in sorted(M.get("grad_norm_by_layer_b0.attn.qkv", {})):
                if st in gsteps and all(("grad_norm_by_layer_" + t) in M and st in M["grad_norm_by_layer_" + t] for t in tensors):
                    common.append(st)
            sample = common[::max(1, len(common)//20)][:20]
            checks = []
            for st in sample:
                s = math.sqrt(sum(M["grad_norm_by_layer_" + t][st] ** 2 for t in tensors))
                checks.append(dict(step=st, layer_l2=s, global_norm=M["grad_norm"][st],
                                   abs_diff=abs(s - M["grad_norm"][st])))
            ident["grad_decomposition"] = checks
        # ---- identities
        ids = []
        def add(name, ok, detail, note=""):
            ids.append(dict(check=name, pass_=bool(ok), detail=detail, note=note))
        if run == "pretrain":
            # ppl
            common = set(M["ppl"]) & set(M["loss"])
            bad = [s for s in common if abs(M["ppl"][s] - math.exp(min(M["loss"][s], 20))) > 1e-6 * max(1, M["ppl"][s])]
            add("ppl = exp(min(loss,20))", len(bad) == 0, "%d/%d 一致，%d 例外" % (len(common)-len(bad), len(common), len(bad)))
            common = set(M["val_ppl"]) & set(M["val_loss"])
            bad = [s for s in common if abs(M["val_ppl"][s] - math.exp(min(M["val_loss"][s], 20))) > 1e-6 * max(1, M["val_ppl"][s])]
            add("val_ppl = exp(min(val_loss,20))", len(bad) == 0, "%d/%d" % (len(common)-len(bad), len(common)))
            common = set(M["tokens"]) & set(M["loss"])
            bad = [s for s in common if M["tokens"][s] != s * 32768]
            add("tokens = step × 32768", len(bad) == 0, "%d/%d" % (len(common)-len(bad), len(common)))
            # epoch
            tk = None
            for p in json.load(open(os.path.join(cfg["data"], "params_pretrain.json")))["values"]:
                if p["name"] == "train_tokens": tk = float(p["valueCurrent"])
            common = set(M["epoch"]) & set(M["tokens"])
            bad = [s for s in common if abs(M["epoch"][s] - M["tokens"][s]/tk) > 1e-5]
            add("epoch = tokens / train_tokens", len(bad) == 0, "%d/%d（train_tokens=%.0f）" % (len(common)-len(bad), len(common), tk))
            # lr formula
            hi, lo, warm, mx = 6e-4, 6e-5, 2000, 194396
            bad = []
            for s, v in M["lr"].items():
                t = s - 1
                if t < warm: exp = hi * (t + 1) / warm
                else:
                    p = (t - warm) / max(1, mx - warm)
                    exp = lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * p))
                if abs(v - exp) > 1e-9 + 1e-6 * abs(exp): bad.append(s)
            add("lr = warmup + cosine", len(bad) == 0, "%d/%d 一致（用 step−1）" % (len(M["lr"])-len(bad), len(M["lr"])))
            # best_val cummin
            vals = [(s, v) for s, v in sorted(M["val_loss"].items())]
            best = float("inf"); bad = 0
            for s, v in vals:
                best = min(best, v)
                if abs(M["best_val"].get(s, best) - best) > 1e-9: bad += 1
            add("best_val = cummin(val_loss)", bad == 0, "%d 个 eval 点，%d 例外" % (len(vals), bad))
            add("vram_peak 恒定", len(set(round(v, 3) for v in M["vram_peak"].values())) <= 2,
                "unique=%d，首值 %.2f，末值 %.2f" % (len(set(M["vram_peak"].values())), M["vram_peak"][min(M["vram_peak"])], M["vram_peak"][max(M["vram_peak"])]),
                "恒定说明它是启动峰值，不是稳态")
            # vram peak monotone
            pv = [M["vram_peak"][s] for s in sorted(M["vram_peak"])]
            add("vram_peak 单调不减", all(b >= a - 1e-9 for a, b in zip(pv, pv[1:])), "%d 点" % len(pv))
        else:
            common = set(M["ppl"]) & set(M["loss"])
            bad = [s for s in common if abs(M["ppl"][s] - math.exp(min(M["loss"][s], 20))) > 1e-6 * max(1, M["ppl"][s])]
            add("ppl = exp(min(loss,20))", len(bad) == 0, "%d/%d" % (len(common)-len(bad), len(common)))
            vb = M["val_base"][0] if 0 in M["val_base"] else min(M["val_base"].values())
            common = set(M["val_delta"]) & set(M["val_loss"])
            bad = [s for s in common if abs(M["val_delta"][s] - (M["val_loss"][s] - vb)) > 1e-9]
            add("val_delta = val_loss − val_base", len(bad) == 0, "%d/%d，val_base=%.5f" % (len(common)-len(bad), len(common), vb))
            common = set(M["tokens"]) & set(M["loss"])
            bad = [s for s in common if M["tokens"][s] != s * 8192]
            add("tokens = step × 8192", len(bad) == 0, "%d/%d" % (len(common)-len(bad), len(common)))
            common = set(M["progress"]) & set(M["loss"])
            bad = [s for s in common if abs(M["progress"][s] - s / 8883) > 1e-9]
            add("progress = step / total", len(bad) == 0, "%d/%d" % (len(common)-len(bad), len(common)))
            # improved / best
            seq = sorted(M["val_loss"].items()); best = float("inf"); bad = 0; n_imp = 0
            for s, v in seq:
                imp = v < best
                if imp: best = v; n_imp += 1
                if s in M["improved"] and bool(M["improved"][s]) != imp: bad += 1
            add("improved = (val_loss < best)", bad == 0, "%d 个 eval 点，%d 次改善，%d 例外" % (len(seq), n_imp, bad))
            # epoch = examples / train_examples
            tx = None
            for p in json.load(open(os.path.join(cfg["data"], "params_sft.json")))["values"]:
                if p["name"] == "train_examples": tx = float(p["valueCurrent"])
            common = set(M["epoch"]) & set(M["examples"])
            bad = [s for s in common if abs(M["epoch"][s] - M["examples"][s]/tx) > 1e-6]
            add("epoch = examples / train_examples", len(bad) == 0, "%d/%d（train_examples=%.0f）" % (len(common)-len(bad), len(common), tx))
            add("vram_peak 恒定", len(set(round(v, 3) for v in M["vram_peak"].values())) <= 3,
                "首值 %.2f，末值 %.2f" % (M["vram_peak"][min(M["vram_peak"])], M["vram_peak"][max(M["vram_peak"])]))
        # ---- final summary
        summary = dict(run=run, experiment=cfg["exp"], total_steps=total,
                       metric_names=len(M)+len([k for k in CONST if k not in M]), points=sum(len(v) for v in M.values()),
                       final_step=total,
                       first_step=min(s for v in M.values() for s in v),
                       phases=phases, decomposition=dec, identities=ids,
                       params={p["name"]: p["valueCurrent"] for p in json.load(open(os.path.join(cfg["data"], "params_%s.json" % run)))["values"]},
                       log_rows=len(parse_log(cfg["log"], run)))
        json.dump(summary, open(os.path.join(cfg["data"], "summary_stats.json"), "w"), indent=1)
        # ---- log metrics
        lg = parse_log(cfg["log"], run)
        with open(os.path.join(cfg["data"], "log_metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lg[0].keys())); w.writeheader(); w.writerows(lg)
        # ---- samples
        sm = parse_samples(run, cfg["data"])
        with open(os.path.join(cfg["data"], "samples.jsonl"), "w") as f:
            for r in sm:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(run, "metrics", len(M), "points", summary["points"], "logs", len(lg), "samples", len(sm))

if __name__ == "__main__":
    main()
