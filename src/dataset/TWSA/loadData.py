import pandas as pd
import numpy as np
import os
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

current_dir = os.path.dirname(os.path.abspath(__file__))


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        print(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def _load_excel(filename):
    path = os.path.join(current_dir, "table", filename)
    return pd.read_excel(path, sheet_name="Sheet1")


def _process_features(df, target_dates, remove_dates):
    # 识别目标列和需要移除的列
    target_cols = [col for col in df.columns
                   if pd.to_datetime(col, errors='coerce') in target_dates]
    remove_cols = [col for col in df.columns
                   if pd.to_datetime(col, errors='coerce') in remove_dates] + ['lon', 'lat']

    # 分离特征和目标
    y = df[target_cols].values
    X = df.drop(columns=target_cols + remove_cols).values
    return X, y


class DataProcessor:
    def __init__(self, mode, time_steps=12):
        self.mode = mode
        self.time_steps = time_steps
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.X_lstm = None
        self.y_lstm = None
        self.dataset = None
        self._load_data()

    def _load_data(self):
        # 数据加载逻辑
        if self.mode == 'predict':
            df = _load_excel("JPL.xlsx")
            target_dates = pd.date_range(start="2016-01-01", end="2016-12-01", freq="MS")
            remove_dates = pd.date_range(start="2017-05-01", end="2018-05-01", freq="MS")
        else:
            df = _load_excel(f"{self.mode}.xlsx")
            target_dates = pd.date_range(start="2017-05-01", end="2018-05-01", freq="MS")
            remove_dates = []

        # 特征工程
        X, y = _process_features(df, target_dates, remove_dates)

        # 数据标准化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)

        # 创建时序数据集
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)

        # 创建PyTorch Dataset
        self.dataset = TimeSeriesDataset(X_seq, y_seq)

    def _create_sequences(self, X, y):
        X_seq, y_seq = [], []
        for i in range(len(X) - self.time_steps):
            X_seq.append(X[i:i + self.time_steps])
            y_seq.append(y[i])  # 可根据需要调整偏移量
        return np.array(X_seq), np.array(y_seq)

    def get_data_loader(self, batch_size=16, shuffle=True):
        return DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=True  # 避免最后一个不完整的batch
        )


# 使用示例
if __name__ == "__main__":
    # 训练模式
    train_processor = DataProcessor(mode='JPL')
    train_loader = train_processor.get_data_loader()

    # 测试模式
    test_processor = DataProcessor(mode='JPL')
    test_loader = test_processor.get_data_loader(shuffle=False)

    # 查看数据形状
    sample_X, sample_y = next(iter(train_loader))
    print(f"Batch X shape: {sample_X.shape}")  # (batch, timesteps, features)
    print(f"Batch y shape: {sample_y.shape}")  # (batch, client_targets)

    # 数据统计
    print(f"Total training samples: {len(train_processor.dataset)}")
    print(f"Feature range after scaling: [{train_processor.scaler_X.data_min_}, {train_processor.scaler_X.data_max_}]")