# -*- coding: utf-8 -*-
"""
predict_single.py — 单条数据推理测试脚本

输入一条数据（npz 测试集索引 / wav 文件），输出真实标签与预测标签。
自动识别 checkpoint 格式与模型结构，兼容当前所有模型与输入格式：

  A) main.py 字典包格式（save/ 下 ICBHI Patch-Mix 系列）
     {'args','model','classifier',...}，任意 backbone（ast/ast_fbe/ast_cnn_dual/
     ast_bandaware/ssast/...），输入走 fbank 频谱图流水线
  B) 裸 state_dict（sam_bandaware / sam_original_sprsound / sam_bandaware_sprsound）
     CustomAST 或 CustomASTBandAware，自动推断类别数(4/5/7)与是否含 Band 模块，
     输入走 ASTFeatureExtractor 波形流水线

用法示例：
    # ICBHI 4 类（sam_bandaware full 配置），从 npz 测试集取第 42 条
    python predict_single.py --ckpt sam_bandaware/checkpoints/full/best_model.pth \
        --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 42

    # SPRSound 7 类，取第 100 条
    python predict_single.py --ckpt sam_original_sprsound/checkpoints/abl_full/best_model.pth \
        --npz sam_original_sprsound/sprsound_event_7class.npz --index 100

    # SPRSound 5 类，取第 3 条
    python predict_single.py --ckpt sam_bandaware_sprsound/checkpoints/full/best_model.pth \
        --npz sam_bandaware_sprsound/sprsound_data.npz --index 3

    # main.py 格式 checkpoint（ICBHI Patch-Mix 系列）
    python predict_single.py --ckpt save/icbhi_ast_patchmix_cl_torch201_seed1/best.pth \
        --npz sam_bandaware/icbhi_ast_16k_8s_metadata.npz --index 0

    # 直接喂 wav 文件（真实标签可选）
    python predict_single.py --ckpt <any.ckpt> --wav test.wav [--true-label 3]

    # 一次测多条
    python predict_single.py --ckpt ... --npz ... --index 0,5,100
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))

# Windows 控制台默认 GBK，打不出 ✅/█ 等符号，统一改用 UTF-8 输出
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---- 各数据集的类别名（按类别数自动选择，也可用 --class-names 覆盖）----
CLASS_NAMES = {
    2: ['Normal', 'Abnormal'],                                   # ICBHI 二分类
    4: ['Normal', 'Crackle', 'Wheeze', 'Both'],                  # ICBHI 肺音 4 类
    5: ['Normal', 'DAS', 'CAS', 'CAS & DAS', 'Poor Quality'],    # SPRSound 记录级 5 类
    7: ['Normal', 'Rhonchi', 'Wheeze', 'Stridor',                # SPRSound 事件级 7 类
        'Coarse Crackle', 'Fine Crackle', 'Wheeze+Crackle'],
}


# =====================================================================
# 裸 state_dict 通用模型类（与三个项目目录中的实现结构一致：
#   sam_bandaware/src/model.py、sam_original_sprsound/train_event.py、
#   sam_bandaware_sprsound/src/model_bandaware.py
# 状态字典键名完全相同，故一处定义即可加载全部裸权重 checkpoint）
# =====================================================================
class BandImportanceEstimator(nn.Module):
    """频段重要性估计器（与 src/model_bandaware.py 同构）"""

    def __init__(self, embed_dim=768, hidden=192, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, band_features):
        scores = self.mlp(band_features).squeeze(-1) / self.temperature
        return F.softmax(scores, dim=-1)


class GenericAST(nn.Module):
    """
    CustomAST / CustomASTBandAware 通用推理类。
    状态字典键：ast.*、classifier.1.*，可选 band_importance_estimator.mlp.*
    推理路径（patch_mix=False）：last_hidden_state 均值池化 → classifier，
    与 plain / BandAware 两种实现的 logits 计算完全一致。
    """

    def __init__(self, num_classes, dropout=0.3, band_hidden=None):
        super().__init__()
        from transformers import ASTModel
        self.ast = ASTModel.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593')
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, num_classes),
        )
        if band_hidden is not None:
            self.band_importance_estimator = BandImportanceEstimator(768, band_hidden)

    def forward(self, x):
        emb = self.ast(x).last_hidden_state.mean(dim=1)
        return self.classifier(emb)


def strip_module_prefix(state_dict):
    """去掉 DataParallel 的 'module.' 前缀（保险用）"""
    if state_dict and next(iter(state_dict)).startswith('module.'):
        return {k[len('module.'):]: v for k, v in state_dict.items()}
    return state_dict


def detect_bare_model(state_dict):
    """
    从状态字典推断 (num_classes, band_hidden)。
    num_classes 由 classifier.*.weight 形状得出；
    band_hidden 由 band_importance_estimator.mlp.0.weight 形状得出（不存在则为 None）。
    """
    num_classes, band_hidden = None, None
    for k, v in state_dict.items():
        if k.startswith('classifier.') and k.endswith('.weight') and v.dim() == 2:
            num_classes = v.shape[0]
        elif k == 'band_importance_estimator.mlp.0.weight':
            band_hidden = v.shape[0]
    if num_classes is None:
        raise KeyError('状态字典里找不到 classifier 权重，无法推断类别数')
    return num_classes, band_hidden


def build_bare_model(state_dict, device):
    """构建并加载裸 state_dict 模型（strict=True 保证键名完全对上）"""
    num_classes, band_hidden = detect_bare_model(state_dict)
    model = GenericAST(num_classes, band_hidden=band_hidden).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            '状态字典与模型结构不匹配：\n'
            f'  缺失键: {missing}\n  多余键: {unexpected}')
    model.eval()
    desc = f"CustomASTBandAware({num_classes}类)" if band_hidden is not None \
        else f"CustomAST({num_classes}类)"
    return model, num_classes, desc


# =====================================================================
# main.py 字典包格式（ICBHI Patch-Mix 系列）
# =====================================================================
def fill_args_defaults(args):
    """用 main.py 解析器的默认值补齐旧 checkpoint 里缺失的新参数"""
    import main as main_mod
    old_argv = sys.argv
    sys.argv = ['main.py']
    try:
        defaults = main_mod.parse_args()
    finally:
        sys.argv = old_argv
    for k, v in vars(defaults).items():
        if not hasattr(args, k):
            setattr(args, k, v)
    # set_loader 在运行时才会设置的字段，这里兜底
    if not hasattr(args, 'h') or args.h is None:
        args.h, args.w = 798, 128
    return args


def build_main_model(ckpt, device):
    """重建 main.py 格式模型（model + classifier），权重从 ckpt 加载"""
    from types import SimpleNamespace
    import main as main_mod

    args = ckpt['args']
    if isinstance(args, dict):
        args = SimpleNamespace(**args)
    args = fill_args_defaults(args)

    # set_model 里写死 .cuda()；CPU 环境下打个补丁保持可用
    if device.type == 'cpu':
        torch.nn.Module.cuda = lambda self, *a, **k: self

    model, classifier, projector, criterion, optimizer = main_mod.set_model(args)

    def _load(module, state):
        state = strip_module_prefix(state)
        target = module.module if isinstance(module, nn.DataParallel) else module
        target.load_state_dict(state)

    _load(model, ckpt['model'])
    _load(classifier, ckpt['classifier'])
    model.eval()
    classifier.eval()

    n_cls = getattr(args, 'n_cls', None)
    names = list(getattr(args, 'cls_list', []) or [])
    desc = f"main.py/{getattr(args, 'model', '?')} ({n_cls}类)"
    return model, classifier, args, n_cls, names, desc


# =====================================================================
# 输入预处理
# =====================================================================
def load_waveform(npz_path, split, index):
    """从预处理 npz 取第 index 条波形与真实标签"""
    data = np.load(npz_path)
    key_x, key_y = f'X_{split}', f'y_{split}'
    if key_x not in data:
        raise KeyError(f'{npz_path} 里没有 {key_x}，可用键: {list(data.keys())}')
    wav = np.asarray(data[key_x][index], dtype=np.float32)
    y_true = int(data[key_y][index]) if key_y in data else None
    return wav, y_true


def load_wav_file(path):
    """任意 wav 文件 → 16kHz 单声道 float32 波形"""
    import librosa
    wav, _ = librosa.load(path, sr=16000, mono=True)
    return wav.astype(np.float32)


def fit_len(wav, target=128000):
    """8 秒整形：过长截断，过短循环补齐（与 preprocess.py 的 cyclic_padding 一致）"""
    if len(wav) >= target:
        return wav[:target]
    reps = int(np.ceil(target / len(wav)))
    return np.tile(wav, reps)[:target]


_PROCESSOR = None


def get_processor():
    """ASTFeatureExtractor 单例（全测试集评估时避免重复加载）"""
    global _PROCESSOR
    if _PROCESSOR is None:
        from transformers import ASTFeatureExtractor
        _PROCESSOR = ASTFeatureExtractor.from_pretrained(
            'MIT/ast-finetuned-audioset-10-10-0.4593')
    return _PROCESSOR


def preprocess_bare(wav, device):
    """HF-AST 波形流水线（与 src/dataset.py 的 ASTDataset 一致）"""
    processor = get_processor()
    inputs = processor(wav, sampling_rate=16000, return_tensors='pt')
    return inputs.input_values.to(device)          # (1, seq_len)


def preprocess_main(wav, args, device):
    """main.py fbank 频谱图流水线（与 util/icbhi_dataset.py 的 __getitem__ 一致）"""
    import torchvision.transforms as transforms
    from util.icbhi_util import cut_pad_sample_torchaudio, generate_fbank

    audio = torch.tensor(wav, dtype=torch.float32).view(1, -1)   # (1, N)
    target = int(getattr(args, 'desired_length', 8) * getattr(args, 'sample_rate', 16000))
    # npz 波形已是精确 8s 时跳过 cut_pad，避免额外 fade-out 改动尾部
    if audio.shape[-1] != target:
        audio = cut_pad_sample_torchaudio(audio, args)
    image = generate_fbank(audio, 16000, n_mels=getattr(args, 'n_mels', 128))
    # (T, 128, 1) numpy → ToTensor → (1, T, 128)，再 Resize 到训练时的 (h, w)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(size=(int(args.h * args.resz), int(args.w * args.resz))),
    ])
    x = transform(image).unsqueeze(0)              # (1, 1, h, w)
    return x.to(device)


def _forward_batch(xb, model, classifier, is_main_fmt):
    """单批前向 → logits (B, C)"""
    if is_main_fmt:
        feats = model(xb)
        if isinstance(feats, tuple):
            feats = feats[0]
        return classifier(feats)
    out = model(xb)
    return out[0] if isinstance(out, tuple) else out


def score_lines(y_true, y_pred, n_cls):
    """
    Sp/Se/Score 双口径文本行（与 evaluate.py 同公式）：
      S_p          = 正常样本判为 Normal 的比例（正常类召回）
      S_e(2c)      = 异常样本被判成任一异常类（2-class 折叠）
      S_e(4c)      = 异常样本精确命中（Patch-Mix Eq.1）
      Score(2c/4c) = (S_p + S_e) / 2
    正常或异常样本缺失时返回 None（该口径无定义）。
    """
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_cls and 0 <= p < n_cls:
            cm[t, p] += 1
    sp_den = int(cm[0].sum())
    abn_den = int(cm[1:].sum()) if n_cls > 1 else 0
    if sp_den == 0 or abn_den == 0:
        return None
    sp = cm[0, 0] / sp_den * 100
    se2c = cm[1:, 1:].sum() / abn_den * 100
    se4c = np.diag(cm)[1:].sum() / abn_den * 100
    lines = [f'S_p (shared):         {sp:6.2f}%']
    if n_cls <= 2:
        lines.append(f'S_e:                  {se2c:6.2f}%   Score: {(sp + se2c) / 2:6.2f}%')
    else:
        lines.append(f'S_e 4-class exact:    {se4c:6.2f}%   Score(4c): {(sp + se4c) / 2:6.2f}%')
        lines.append(f'S_e 2-class abnormal: {se2c:6.2f}%   Score(2c): {(sp + se2c) / 2:6.2f}%')
    return lines


def evaluate_full_set(npz_path, split, model, classifier, margs, is_main_fmt, n_cls,
                      device, batch_size=16):
    """在整个 split 上批量推理（与 evaluate.py 同口径），返回 (y_true, y_pred)"""
    data = np.load(npz_path)
    X = data[f'X_{split}']
    y = np.asarray(data[f'y_{split}'], dtype=np.int64)
    n = len(y)
    preds = np.zeros(n, dtype=np.int64)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xs = []
            for i in range(s, e):
                wav = fit_len(np.asarray(X[i], dtype=np.float32))
                xs.append(preprocess_main(wav, margs, device) if is_main_fmt
                          else preprocess_bare(wav, device))
            xb = torch.cat(xs, dim=0)
            logits = _forward_batch(xb, model, classifier, is_main_fmt)
            preds[s:e] = logits.argmax(dim=1).cpu().numpy()
    if n_cls == 2:   # 4 类真实标签折叠为 normal/abnormal
        y = np.where(y > 0, 1, 0)
    return y, preds


# =====================================================================
# 主流程
# =====================================================================
def parse_indices(spec):
    """支持 '42'、'0,5,100'、'0-9'、'10-19,42' 形式的索引列表"""
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description='单条数据推理测试（真实标签 vs 预测标签）')
    ap.add_argument('--ckpt', required=True, help='checkpoint 路径（main.py 字典包或裸 state_dict）')
    ap.add_argument('--npz', default=None,
                    help='预处理 npz 路径（含 X_test/y_test 或 X_train/y_train）')
    ap.add_argument('--index', default=None,
                    help='指定批量测试：样本索引，支持 42 / 0,5,100 / 0-9 / 10-19,42')
    ap.add_argument('--random', type=int, default=None, metavar='N',
                    help='随机批量测试：从 npz 的 split 中随机抽取 N 条（与 --index 二选一）')
    ap.add_argument('--seed', type=int, default=0,
                    help='随机批量测试的随机种子（默认 0，可复现）')
    ap.add_argument('--split', default='test', choices=['test', 'train'],
                    help='取 npz 的 test 还是 train 部分（默认 test）')
    ap.add_argument('--wav', default=None, help='单条 wav 文件路径（与 --npz 二选一）')
    ap.add_argument('--true-label', type=int, default=None,
                    help='wav 模式下手动指定真实标签（可选）')
    ap.add_argument('--class-names', nargs='+', default=None,
                    help='覆盖类别名列表（默认按类别数自动选择）')
    ap.add_argument('--device', default=None, help="cuda / cpu（默认自动）")
    ap.add_argument('--no_full_eval', action='store_true',
                    help='跳过全测试集指标评估（--npz 模式默认会评估整个 split 输出 Sp/Se/Score）')
    args = ap.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    # ---------- 1. 加载 checkpoint 并自动识别格式 ----------
    print(f'加载 checkpoint: {args.ckpt}')
    ckpt = torch.load(args.ckpt, map_location='cpu')
    is_main_fmt = isinstance(ckpt, dict) and {'args', 'model'} <= set(ckpt.keys())

    if is_main_fmt:
        model, classifier, margs, n_cls, names, desc = build_main_model(ckpt, device)
        fmt_txt = 'main.py 字典包'
    else:
        state = strip_module_prefix(ckpt)
        model, n_cls, desc = build_bare_model(state, device)
        classifier, margs = None, None
        names, fmt_txt = [], '裸 state_dict'

    if args.class_names:
        names = args.class_names
    elif not names:
        names = CLASS_NAMES.get(n_cls, [f'Class {i}' for i in range(n_cls)])
    if len(names) != n_cls:
        print(f'⚠️  类别名数量({len(names)})与模型类别数({n_cls})不一致，仅用索引显示')

    def name_of(label_id):
        return names[label_id] if 0 <= label_id < len(names) else '?'

    print(f'模型:      {desc}')
    print(f'格式:      {fmt_txt}')

    # ---------- 2. 准备输入样本 ----------
    samples = []   # 每项 (描述, 波形, 真实标签)
    test_mode_txt = ''
    if args.npz:
        if args.index is not None and args.random is not None:
            ap.error('--index（指定批量）与 --random（随机批量）不能同时使用')
        if args.index is None and args.random is None:
            ap.error('--npz 模式需要 --index（指定批量）或 --random N（随机批量）')
        data = np.load(args.npz)
        key_x, key_y = f'X_{args.split}', f'y_{args.split}'
        if key_x not in data:
            raise KeyError(f'{args.npz} 里没有 {key_x}，可用键: {list(data.keys())}')
        X_split, y_split = data[key_x], data[key_y]
        n_total = len(y_split)
        if args.random is not None:
            k = min(args.random, n_total)
            rng = np.random.default_rng(args.seed)
            indices = sorted(rng.choice(n_total, size=k, replace=False).tolist())
            test_mode_txt = f'随机批量测试：从 {args.split} 随机抽取 {k}/{n_total} 条 (seed={args.seed})'
        else:
            indices = parse_indices(args.index)
            test_mode_txt = f'指定批量测试：--index {args.index}（{len(indices)} 条）'
        for idx in indices:
            wav = np.asarray(X_split[idx], dtype=np.float32)
            y_true = int(y_split[idx]) if key_y in data else None
            desc_in = f'{os.path.basename(args.npz)} {args.split}[{idx}]'
            samples.append((desc_in, wav, y_true))
    elif args.wav:
        wav = load_wav_file(args.wav)
        samples.append((os.path.basename(args.wav), wav, args.true_label))
        test_mode_txt = 'wav 单文件测试'
    else:
        ap.error('需要 --npz (--index 或 --random) 或 --wav 其中之一')

    print(f'测试方式:  {test_mode_txt}')

    # ---------- 3. 逐条推理 ----------
    n_correct, n_labeled = 0, 0
    y_true_list, y_pred_list = [], []      # 用于汇总 Sp / Se / Score
    for desc_in, wav, y_true in samples:
        wav = fit_len(wav)   # 8s 整形（128000 采样点 @16kHz）
        print('\n' + '=' * 62)
        print(f'输入:      {desc_in}   ({len(wav)/16000:.1f}s @16kHz)')
        print('-' * 62)

        with torch.no_grad():
            x = preprocess_main(wav, margs, device) if is_main_fmt else preprocess_bare(wav, device)
            logits = _forward_batch(x, model, classifier, is_main_fmt)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred = int(probs.argmax())

        # ---- 真实标签（必要时折叠到模型类别数）----
        if y_true is None:
            print('真实标签:  (未知，可用 --true-label 指定)')
        else:
            y_disp = y_true
            note = ''
            if n_cls == 2 and y_true > 1:        # 4类肺音 → 2类 normal/abnormal 折叠
                y_disp = 1 if y_true > 0 else 0
                note = f'（由 {y_true} 折叠）'
            ok = (y_disp == pred)
            n_labeled += 1
            n_correct += ok
            y_true_list.append(y_disp)
            y_pred_list.append(pred)
            mark = '✅ 正确' if ok else '❌ 错误'
            print(f'真实标签:  {y_disp} ({name_of(y_disp)}) {note}')
            print(f'预测标签:  {pred} ({name_of(pred)})   {mark}')

        print(f'置信度:   {probs[pred]*100:.2f}%')
        print('各类概率:')
        for i, p in enumerate(probs):
            bar = '█' * int(round(p * 20))
            print(f'  {name_of(i):<16s} {p*100:6.2f}%  {bar}')

    # ---------- 4. 选中样本汇总 ----------
    if n_labeled > 0:
        print('\n' + '=' * 62)
        print(f'选中样本: {n_correct}/{n_labeled} 正确  (Acc {n_correct/n_labeled*100:.2f}%)')
        lines = score_lines(y_true_list, y_pred_list, n_cls)
        if lines:   # 选中样本同时含正常/异常样本时才打印（单条无法计算）
            print('\n'.join(lines))

    # ---------- 5. 全测试集指标（与 evaluate.py 同口径）----------
    if args.npz and not args.no_full_eval:
        print('\n' + '=' * 62)
        print(f'全测试集评估: {os.path.basename(args.npz)} {args.split}  (批量推理中...)')
        y_all, p_all = evaluate_full_set(args.npz, args.split, model, classifier, margs,
                                         is_main_fmt, n_cls, device)
        n_all = len(y_all)
        acc_all = float((y_all == p_all).mean() * 100) if n_all else 0.0
        print(f'样本数: {n_all}    Acc: {acc_all:.2f}%')
        lines = score_lines(y_all, p_all, n_cls)
        if lines:
            print('\n'.join(lines))


if __name__ == '__main__':
    main()
