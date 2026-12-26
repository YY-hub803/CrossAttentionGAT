import os
import time
import numpy as np
import torch
from ..utils import vis

def saveModel(outFolder, model, epoch, modelName='model'):
    modelFile = os.path.join(outFolder, modelName + '_ep' + str(epoch) + '.pt')
    torch.save(model, modelFile)


class _SubSeq:
    """把长序列切一段，包装成 model.forward 需要的 dataset 接口（len + 下标）。"""

    def __init__(self, base, start, length):
        self.base, self.start, self.length = base, start, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.base[self.start + i]


def _stack_y(seq, device):
    return torch.stack([seq[t]['water'].y for t in range(len(seq))], dim=1).to(device)


def train(model, Train, Val, LossFun, num_epochs, base_lr, saveFolder, device,
          chunk_len=12, steps_per_epoch=12, patience=20, min_delta=1e-4, seed=42,
          block_len=None):
    """
    采样方式改造（模型主体流程不变）：

    原版  model(Train) 一次前向覆盖整段序列 -> 每个 epoch 只产生 1 次 optimizer.step()，
          再叠加 patience=10 的早停，实际只训练了 65 步就停了，权重离收敛很远。

    本版  每个 epoch 随机截取 steps_per_epoch 个长度 chunk_len 的片段，各自反传更新，
          梯度只在片段内回传（truncated BPTT）。epoch 数不变的前提下更新次数提升约 10 倍，
          单 epoch 耗时基本不变。

    chunk_len       片段长度，建议 12~24（与 config 的 history 对齐）
    steps_per_epoch 每个 epoch 的更新次数，建议 10~20
    patience        早停耐心；单步 val loss 噪声大，10 太容易误停，建议 >= 20
    block_len       可选。给定时按该长度对齐切块（整年 12）：训练片段起点只在块边界
                    （不跨年），验证按块分别冷启动前向再拼接（与测试口径一致）
    """
    model = model.to(device)
    LossFun = LossFun.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode='min', factor=0.5, patience=8, min_lr=1e-5)

    model_name = model.__class__.__name__
    lossFun_name = LossFun.__class__.__name__

    if saveFolder is not None:
        if not os.path.isdir(saveFolder):
            os.makedirs(saveFolder)
        runFile = os.path.join(saveFolder, 'run_printLoss.csv')
        rf = open(runFile, 'w+')

    early_stop_counter = 0
    best_val_loss = float('inf')
    rng = np.random.RandomState(seed)
    seq_len = len(Train)
    if block_len:
        chunk_len = int(block_len)
    chunk_len = min(chunk_len, seq_len)

    print(f"\n--- 开始训练 {model_name} 模型 ({device}) | "
          f"chunk={chunk_len} x {steps_per_epoch} 步/epoch ---")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()

        # ---- 随机片段采样 + 截断 BPTT ----
        if block_len:
            n_block = max(seq_len // block_len, 1)
            starts = rng.randint(0, n_block, size=steps_per_epoch) * block_len
        else:
            starts = rng.randint(0, seq_len - chunk_len + 1, size=steps_per_epoch)
        train_loss_sum = 0.0
        for s in starts:
            seq = _SubSeq(Train, int(s), chunk_len)
            outputs = model(seq)
            loss = LossFun(outputs, _stack_y(seq, device))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            train_loss_sum += float(loss)
        train_loss = train_loss_sum / len(starts)

        # ---- 验证：与测试阶段口径一致（block_len 时按整年分块冷启动前向）----
        model.eval()
        with torch.no_grad():
            if block_len:
                outs, ys = [], []
                for s0 in range(0, len(Val), block_len):
                    part = _SubSeq(Val, s0, min(block_len, len(Val) - s0))
                    outs.append(model(part))
                    ys.append(_stack_y(part, device))
                val_out = torch.cat(outs, dim=1)
                Val_loss = float(LossFun(val_out, torch.cat(ys, dim=1)))
            else:
                val_out = model(Val)
                Val_loss = float(LossFun(val_out, _stack_y(Val, device)))
        scheduler.step(Val_loss)

        if Val_loss < best_val_loss - min_delta:
            best_val_loss = Val_loss
            early_stop_counter = 0
            if saveFolder is not None:
                torch.save(model, os.path.join(saveFolder, 'best_model.pt'))
                torch.save(model.state_dict(), os.path.join(saveFolder, 'best_state.pt'))
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"\n 验证集 loss 连续 {patience} 个 epoch 未下降，提前停止训练")
                break

        current_lr = optim.param_groups[0]['lr']
        logStr = ('Epoch {}, time {:.2f}, {}_train {:.4f}, {}_val {:.4f},LR {:.6f}'.format(
            epoch, time.time() - t0, lossFun_name, train_loss, lossFun_name, Val_loss, current_lr))
        print(logStr)
        if saveFolder is not None:
            rf.write(logStr + '\n')

        if current_lr < 1.1e-6 and early_stop_counter >= 5:
            print(f"\nSTOP: 学习率已降至最低 ({current_lr}) 且 Loss 无提升，提前结束。")
            break

    if saveFolder is not None:
        rf.close()
        vis.visualize_loss(saveFolder, lossFun_name)
    return model
