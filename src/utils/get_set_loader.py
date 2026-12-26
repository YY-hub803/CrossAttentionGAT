import torch
from torch_geometric.data import HeteroData
from torch.utils.data import Dataset


class HeteroDataset(Dataset):
    """按时间步索引的异构图样本集。

    每个样本是一个时刻的 HeteroData：
        water.x      [Nw, Fw]   水质节点输入
        water.y      [Nw, Fy]   预测目标
        city.x_dyn   [Nc, Fc]   城市节点时序输入（城市节点已无静态特征）
        *.edge_index / *.edge_attr
    """

    def __init__(self, x_water_seq, y_water_seq, x_city_dyn_seq,
                 edge_attr_dict, edge_index_dict):
        # [num_sites, seq_len, dyn_features]
        self.x_water = x_water_seq
        self.y_water = y_water_seq
        # [num_city, seq_len, dyn_features]
        self.x_city = x_city_dyn_seq

        self.edge_attr_dict = edge_attr_dict or {}   # {edge_type: [E, T, F]}
        self.edge_index_dict = edge_index_dict

        self.num_water_nodes = x_water_seq.size(0)
        self.num_city_nodes = x_city_dyn_seq.size(0)

    def __len__(self):
        return self.x_water.size(1)

    def get_edge_attr(self, data, idx):
        for edge_type, edge_index in self.edge_index_dict.items():
            data[edge_type].edge_index = edge_index.clone()
            if edge_type in self.edge_attr_dict:
                data[edge_type].edge_attr = self.edge_attr_dict[edge_type][:, idx]
            else:
                # 该关系没有边特征：用常量占位，保证 EA-HGT 层能正常运行
                num_edges = edge_index.size(1)
                data[edge_type].edge_attr = torch.ones(
                    num_edges, 1, device=self.x_water.device, dtype=torch.float32)
        return data

    def __getitem__(self, idx):
        data = HeteroData()
        data['water'].num_nodes = self.num_water_nodes
        data['city'].num_nodes = self.num_city_nodes

        # data['water'].x -> [num_water, features]
        data['water'].x = self.x_water[:, idx]
        data['water'].y = self.y_water[:, idx]

        # data['city'].x_dyn -> [num_city, features]
        data['city'].x_dyn = self.x_city[:, idx]
        return self.get_edge_attr(data, idx)


def get_set(Sample_data, edge_index_dict):
    dataset_dict = {}
    for split in ['train', 'val', 'test']:
        dataset_dict[split] = HeteroDataset(
            Sample_data[f'{split}_x'],
            Sample_data[f'{split}_y'],
            Sample_data[f'{split}_x_city'],
            Sample_data[f'{split}_edge'],
            edge_index_dict=edge_index_dict)
    Train, Val, Test = dataset_dict['train'], dataset_dict['val'], dataset_dict['test']
    return Train, Val, Test
