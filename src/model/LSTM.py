import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
# from pathlib import Path
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

current_dir = os.path.dirname(os.path.abspath(__file__))


class CustomLSTM(nn.Module):
    def __init__(self, input_shape, output_dim):
        super(CustomLSTM, self).__init__()

        self.lstm1 = nn.LSTM(
            input_size=input_shape,
            hidden_size=100,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        self.dropout1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(
            input_size=100,
            hidden_size=50,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        self.dropout2 = nn.Dropout(0.2)
        self.fc = nn.Linear(50, output_dim)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        x = self.fc(x[:, -1, :])
        return x


# 训练器类
class LSTMTrainer:
    def __init__(self, model, scaler_y, n_splits=5):
        self.model = model.to(device)
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
        self.scaler_y = scaler_y
        self.kf = KFold(n_splits=n_splits)
        self.best_model_state = None
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'test_mse': None
        }

    def _init_weights(self):
        for name, param in self.model.named_parameters():
            if 'lstm.weight_ih' in name:
                nn.init.xavier_normal_(param)
            elif 'lstm.weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
            elif 'fc.server_weight' in name:
                nn.init.xavier_normal_(param)

    def _train_epoch(self, train_loader):
        self.model.train()
        epoch_loss = 0.0
        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, target)
            loss.backward()
            self.optimizer.step()

            epoch_loss += loss.item() * data.size(0)
        return epoch_loss / len(train_loader.dataset)

    def _validate_epoch(self, val_loader):
        self.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                target = target.to(device)

                outputs = self.model(data)
                val_loss += self.criterion(outputs, target).item() * target.size(0)
        return val_loss / len(val_loader.dataset)

    def _early_stopping(self, val_loss, patience=3):
        if not hasattr(self, 'best_val_loss'):
            self.best_val_loss = float('inf')
            self.counter = 0

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.counter = 0
            # 保存最佳模型状态
            self.best_model_state = self.model.state_dict()
        else:
            self.counter += 1
            if self.counter >= patience:
                return True
        return False

    def train(self, dataloader, client_id, epochs=5):
        for epoch in range(epochs):
            # 训练
            train_loss = self._train_epoch(dataloader)
            # 验证
            val_loss = self._validate_epoch(dataloader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)

            print(f"Epoch {epoch + 1}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f}")

            # 早停检查
            if self._early_stopping(val_loss):
                print("Early stopping triggered")
                break

            # 保存最佳模型
        if self.best_model_state:
            save_path = os.path.normpath(
                os.path.join(current_dir, '..', 'async', 'client', 'server_weight', f'{client_id}.pth')
            )
            torch.save(self.best_model_state, save_path)

    def test(self, dataloader, client_id):
        predictions = []
        true_values = []

        best_model = self.model.load_state_dict(self.best_model_state)
        best_model.eval()

        with torch.no_grad():
            for X_test, y_test in dataloader:
                X_test = X_test.to(device)
                outputs = best_model(X_test).cpu().numpy()
                predictions.extend(outputs)
                true_values.extend(y_test.numpy())

        # 逆标准化
        y_pred = self.scaler_y.inverse_transform(np.array(predictions))
        y_true = self.scaler_y.inverse_transform(np.array(true_values))

        # 计算指标
        mse = mean_squared_error(y_true, y_pred)
        self.history['test_mse'] = mse
        print(f"\nTest Results for Client {client_id}:")
        print(f"MSE: {mse:.4f}")


def FedAvg(client_list):
    # 路径配置
    base_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'async'))
    server_path = os.path.join(base_dir, 'server', 'server_weight', 'server_model.pth')
    client_dir = os.path.join(base_dir, 'client', 'server_weight')

    # 加载服务器初始参数
    server_state = torch.load(server_path, map_location=device, weights_only=True)

    # 初始化参数累加器
    sum_state = {k: torch.zeros_like(v) for k, v in server_state.items()}

    # 遍历客户端进行参数累加
    for client_id in client_list:
        client_path = os.path.join(client_dir, f'{client_id}.pth')
        client_state = torch.load(client_path, map_location=device, weights_only=True)

        # 逐层累加参数
        for key in sum_state:
            sum_state[key] += client_state[key]

    # 计算联邦平均
    num_clients = len(client_list)
    avg_state = {k: v / num_clients for k, v in sum_state.items()}

    # 保存更新后的服务器参数
    torch.save(avg_state, server_path)
    # GPU显存清理
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return avg_state

