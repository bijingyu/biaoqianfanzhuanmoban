from src.config import *
import gc
import torch


# 训练函数
def TrainModel(model, optimizer, data_loader, criterion,
               clip_grad=None, mode='common', teacher_attention=None,
               epochs=None, early_stop_patience=200, verbose=False):
    model.train()
    best_params = model.state_dict().copy()
    best_loss = float('inf')  # 改为跟踪最佳损失值
    early_stop_counter = 0
    history = {'train_loss': [], 'server_train_acc': []}

    # 统一训练循环控制
    max_epochs = epochs if epochs else 1_000_000
    for epoch in range(1, max_epochs + 1):
        epoch_loss, correct, total_samples = 0.0, 0, 0

        for batch in data_loader:
            data, targets = batch[:2]
            data = data.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            batch_size = data.size(0)
            total_samples += batch_size

            _, logits = model(data)

            if mode == 'federated' or mode == 'hybrid':
                loss = criterion(logits, targets, *batch[2:])
            else:
                loss = criterion(logits, targets)

            optimizer.zero_grad(set_to_none=True)

            loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, foreach=True, error_if_nonfinite=False)
            optimizer.step()

            # 统计损失
            epoch_loss += loss.item() * batch_size
            # 统计精度
            predict = logits.argmax(dim=1)
            targets_labels = targets.argmax(dim=1) if targets.dim() > 1 else targets
            correct += torch.sum(predict == targets_labels).item()

            del loss, logits, data, targets, targets_labels, _, batch, predict

        # 计算epoch损失和精度
        epoch_loss /= total_samples
        epoch_acc = 100.0 * correct / total_samples

        # 记录历史数据
        history['train_loss'].append(epoch_loss)
        history['server_train_acc'].append(epoch_acc)

        # 基于损失的早停判断
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_params = model.state_dict()
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_patience and early_stop_counter >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch} with best loss: {best_loss:.4f}")
                break

        if verbose:
            print(f"Epoch {epoch:3d} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

    model.load_state_dict(best_params)
    final_state = model.state_dict()

    # 恢复最佳参数并清理资源
    model.load_state_dict(best_params)
    del best_params
    torch.cuda.empty_cache()
    gc.collect()
    return final_state, history['server_train_acc'], history['train_loss']
