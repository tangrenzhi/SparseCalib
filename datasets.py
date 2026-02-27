from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch
from functools import wraps
import textwrap
from tqdm import tqdm
import pickle
import math
from collections import Counter
import json
from typing import Union, List


def numToBinarArrayWithWidth(x: Union[list, int, np.ndarray], width=32):
    """
    将x转化为二进制表示形式
    """
    if isinstance(x, list):
        x_arr = np.array(x, dtype=">u4")[:, None]
    elif isinstance(x, np.ndarray):
        x_arr = x.astype(">u4")[:, None]
    elif isinstance(x, int):
        x_arr = np.array([x], dtype='>u4')[:, None]
    else:
        raise ValueError("x类型错误")
    x_arr = x_arr.view(np.uint8)
    bit_array = np.unpackbits(x_arr, axis=1)
    res_array = bit_array[:,-width:]
    return res_array

# a = [1,2,3,4,266]
# x = numToBinarArrayWithWidth(a, 18)
# print(x)


def binary_tensor_to_decimal(binary_tensor: torch.Tensor, device='cuda:0'):
    """
    将具有批次维度的二进制 Tensor 向量转换为十进制数
    :param binary_tensor: 具有批次维度的二进制 Tensor，形状为 (batch_size, num_bits)
    :return: 十进制数的 Tensor，形状为 (batch_size,)
    """
    batch_size, num_bits = binary_tensor.shape
    powers = 2 ** torch.arange(num_bits - 1, -1, -1, dtype=torch.float32)
    # 扩展 powers 维度以匹配 binary_tensor 形状进行逐元素相乘
    powers = powers.unsqueeze(0).expand(batch_size, -1).to(device)
    decimal_numbers = torch.sum(binary_tensor * powers, dim=1)
    return decimal_numbers.to(torch.int32)

def binaryTensorToDecimal(binary_tensor, device='cuda:0'):
    """
    将具有批次维度的二进制 Tensor 向量转换为十进制数
    :param binary_tensor: 具有批次维度的二进制 Tensor，形状为 (batch_size, num_bits)
    :return: 十进制数的 Tensor，形状为 (batch_size,)
    """
    if isinstance(binary_tensor, torch.Tensor):
        batch_size, num_bits = binary_tensor.shape
        powers = 2 ** torch.arange(num_bits - 1, -1, -1, dtype=torch.float32)
        # 扩展 powers 维度以匹配 binary_tensor 形状进行逐元素相乘
        powers = powers.unsqueeze(0).expand(batch_size, -1).to(device)
        decimal_numbers = torch.sum(binary_tensor * powers, dim=1)
        return decimal_numbers.to(torch.int32)
    else:
        batch_size, num_bits = binary_tensor.shape
        powers = 2 ** np.arange(num_bits-1, -1, -1, dtype=np.uint32)
        integer_value = np.dot(binary_tensor, powers)
        return integer_value
        pass

def toBinarayCode(x:np.array, total_bit_number, block_size, is_add_base=True):
    """
    将整数分解为多个二进制块然后再将每块转化为十进制数, 主要作用于将ID转化为模型输入
    is_add_base: 当输出模型时才需要增加
    """
    block_number = total_bit_number//block_size
    x_arr = x.astype(">u4")[:,None]
    bytes_view = x_arr.view(np.uint8)  # shape (batch_size, 4)
    bit_array = np.unpackbits(bytes_view, axis=1)   # shape (batch_size, 32)
    bit_array = bit_array.reshape(-1, block_number, block_size)
    powers = 2 ** np.arange(block_size - 1, -1, -1)
    powers = powers.reshape(-1,1)
    block_array = np.dot(bit_array, powers)
    res_array = np.squeeze(block_array)
    if is_add_base:
        base_list = [i*(2**block_size) for i in range(block_number)]
        base_array = np.array(base_list).reshape(1, -1)
        res_array = res_array + base_array
    return res_array

def binarayCodeToDecimal(x: np.ndarray):
    """
    仅适用于原数值 bit_num= 32bit, block_size=4
    """
    block_size = 4
    total_bit_num = 32
    batch_size = x.shape[0]
    max_value = 2**block_size - 1
    byte_num = 1 if block_size/8 < 1 else math.ceil(block_size/8)
    if np.sum(x>max_value)>1:
        raise ValueError("max value of input array is error")
    x = x.astype(f">u{byte_num}").view(np.uint8)
    x1 = np.unpackbits(x, axis=1, bitorder='big')  # 这里转化出来是按照8个字节转化出来的
    x1 = x1.reshape(batch_size, -1, block_size)
    x1 = x1[:,1::2,:] #只取奇数行 偶数行为0
    x1 = x1.reshape(batch_size, -1)

     # 计算 2 的幂次
    powers_of_two = 2 ** np.arange(total_bit_num-1, -1, -1, dtype=np.uint32)
    # 将二进制数组转换为整数
    integer_value = np.dot(x1, powers_of_two)
    return integer_value


class MMoENodeAttrIndexDataset(Dataset):
    """
    用于读取节点属性值到节点ID的映射
    """
    def __init__(self, block_size=(4,4), total_bit_number=(32,32),init_num=200, edge_bit_num=32, num_relation=1e6) -> None:
        """
        bit_postion: 从低位开始计算
        """
        super().__init__()
        
        with open('struct/data/node_attr_index.json', 'r', encoding='utf-8') as f:
            attr_index_dict = json.loads(f.read())

        x1_list = []
        x2_list = []
        y_list = []
        self.min_id = None
        self.max_id = None

        with open("struct/data/node_attr_train.npz", 'rb') as f:
            all_data_dict = np.load(f, allow_pickle=True)["data"].item()
            print("加载属性值映射数据...")
            for attr_value, node_list in tqdm(all_data_dict.items()):
                node_number = len(node_list)
                self.min_id = min(node_list) if self.min_id is None or self.min_id>min(node_list) else self.min_id
                self.max_id = max(node_list) if self.max_id is None or self.max_id<max(node_list) else self.max_id

                attr_index = attr_index_dict[attr_value]
                x1 = [attr_index]*(node_number+1)
                x2 = [i for i in range(node_number+1)]
                y = [node_number]
                y.extend(node_list)
                if len(y_list)+len(y) > num_relation:
                    break
                x1_list.extend(x1)
                x2_list.extend(x2)
                y_list.extend(y)

                pass
        x1_data_array = np.asarray(x1_list)
        x2_data_array = np.asarray(x2_list)
        y_data_array = np.asarray(y_list)

        label = toBinarayCode(y_data_array, total_bit_number=32, block_size=4, is_add_base=False)  # 分类数量=2^4=16
        self.label = label
        _x1 = toBinarayCode(x1_data_array, total_bit_number, block_size=block_size)
        _x2 = toBinarayCode(x2_data_array, total_bit_number, block_size=block_size)
        self.x1 = torch.from_numpy(_x1)
        self.x2 = torch.from_numpy(_x2)
        
        self.original_y = torch.from_numpy(y_data_array).long()

        self.y = torch.from_numpy(y_data_array)
        self.len = self.y.size(0)

    def datasetDescribe(self):
        edge_number = self.y.size(0)
    
        describe = f"关系数量:{edge_number} 最大节点ID:{self.max_id} 最小节点ID:{self.min_id}  "
        return describe
    
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        """
        x1: src node id
        x2: 0 is src node's edge number, >1 is edge index
        y: dst id  
        x_lable: dst id bin format
        """
        return self.x1[index], self.x2[index], self.x_lable[index]


class MMoEInfoDstNodeDataset(Dataset):
    """
    用于读取正向边
    """
    def __init__(self, block_size=4, total_bit_number=32,\
                  start_node_id=0, end_node_id=0, num_relation=1e6) -> None:
        """
        bit_postion: 从低位开始计算
        """
        super().__init__()

        # with open("/remote-home/cs_dsns_tangrenzhi/code/selfLeonard/raw_data/after/node_type.npz", 'rb') as f:
        #     node_type = np.load(f)
        #     node_type = node_type['node_type']

        self.end_node_id = end_node_id
        with open("struct/data/edge_info.npy.npz", 'rb') as f:
            edge_info = np.load(f)
            edge_src = edge_info['edge_src']
            edge_dst = edge_info['edge_dst']

        src_id_set = np.unique(edge_src)
        src_id_set = src_id_set[(src_id_set>=start_node_id)]
        # src_id_set = src_id_set[(src_id_set==300)]

        if end_node_id != 0:
            src_id_set = src_id_set[src_id_set<=end_node_id]
        x1_list = []  # 节点ID
        x2_list = []  # 边index
        y_list = []  # 节点ID

        for src_id in tqdm(src_id_set, ascii=True):
            src_index_mask = (edge_src==src_id)
            dst_node_array = edge_dst[src_index_mask]  # 目标节点ID
            edge_number = dst_node_array.shape[0]
            # temp_x1 = [src_id-start_node_id]*(edge_number+1)  # SRC ID 
            temp_x1 = [src_id]*(edge_number+1)  # SRC ID 
            # 如果边的数量已经超过最大num_relation则到此为止
            if end_node_id==0 and len(temp_x1)+len(y_list)>=num_relation:
                self.end_node_id = src_id-1
                break
            x1_list.extend(temp_x1)
            temp_x2 = [i for i in range(1, edge_number+1)]  # DST ID (边ID)
            x2_list.append(0)
            x2_list.extend(temp_x2)
            y_list.append(edge_number)  # 每个节点对应的边数量
            y_list.extend(dst_node_array.tolist()) # DST ID (范围相对较大，且有重复)

        if self.end_node_id == 0:
            self.end_node_id = max(x1_list)

        x1_data_array = np.array(x1_list, dtype=np.int32)
        x2_data_array = np.array(x2_list, dtype=np.int32)
        y_data_array = np.array(y_list, dtype=np.int32)

        label = toBinarayCode(y_data_array, total_bit_number=32, block_size=4, is_add_base=False)  # 分类数量=2^4=16
        self.label = label
        _x1 = toBinarayCode(x1_data_array, total_bit_number, block_size=block_size)
        _x2 = toBinarayCode(x2_data_array, total_bit_number, block_size=block_size)
        self.x1 = torch.from_numpy(_x1)
        self.x2 = torch.from_numpy(_x2)
        
        self.original_y = torch.from_numpy(y_data_array).long()

        self.len = self.original_y.size(0)


    def datasetDescribe(self):
        node_max_id = self.original_x1.max().item()
        edge_number = self._x2.size(0)
        edge_max_id = self.original_y.max().item()
        edge_min_id = self.original_y.min().item()
        describe = f"节点最大ID:{node_max_id}, 边数量:{edge_number}, dst最大ID:{edge_max_id}, dst最小ID:{edge_min_id}\n"
        return describe
    
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        """
        x1: src node id
        x2: 0 is src node's edge number, >1 is edge index
        y: dst id  
        x_lable: dst id bin format
        """
        return self.x1[index], self.x2[index], self.original_y[index],self.label[index]


    

class MMoEInfoSRCNodeDataset(Dataset):
    """
    用于读取反向边
    """
    def __init__(self, block_size=4, total_bit_number=32, num_relation=1e6) -> None:
        """
        bit_postion: 从低位开始计算
        """
        super().__init__()


        with open("/remote-home/cs_dsns_tangrenzhi/code/selfLeonard/raw_data/after/edge_info.npy.npz", 'rb') as f:
            edge_info = np.load(f)
            edge_src = edge_info['edge_src']
            edge_dst = edge_info['edge_dst']

        dst_id_set = np.unique(edge_dst)
        x1_list = []  # 节点ID
        x2_list = []  # 边index
        y_list = []  # 节点ID

        for dst_id in tqdm(dst_id_set, ascii=True):
            dst_index_mask = np.where(edge_dst==dst_id)[0]

            temp_src = edge_src[dst_index_mask]
            temp_src = np.unique(temp_src)
            relation_num = temp_src.shape[0]
            temp_x1 = [dst_id]*(relation_num+1)  # DST ID 
            # 如果边的数量已经超过最大num_relation则到此为止
            if len(temp_x1)+len(y_list)>=num_relation:
                break
            x1_list.extend(temp_x1)
            temp_x2 = [i for i in range(relation_num+1)]  # DST ID (边ID)
            x2_list.extend(temp_x2)
            y_list.append(relation_num)
            y_list.extend(temp_src.tolist()) # SRC ID 无重复

        self.max_id = max(x1_list)
        self.min_id = min(x1_list)
        x1_data_array = np.array(x1_list, dtype=np.int32)
        x2_data_array = np.array(x2_list, dtype=np.int32)
        y_data_array = np.array(y_list, dtype=np.int32)

        label = toBinarayCode(y_data_array, total_bit_number=32, block_size=4, is_add_base=False)  # 分类数量=2^4=16
        self.lable = label
        _x1 = toBinarayCode(x1_data_array, total_bit_number, block_size=block_size)
        _x2 = toBinarayCode(x2_data_array, total_bit_number, block_size=block_size)
        self.x1 = torch.from_numpy(_x1)
        self.x2 = torch.from_numpy(_x2)

        self.original_y = torch.from_numpy(y_data_array).long()
        self.len = self.original_y.size(0)


    def datasetDescribe(self):
        node_max_id = self.original_x1.max().item()
        edge_number = self.y.size(0)
        edge_max_id = self.max_id
        edge_min_id = self.min_id
        describe = f"节点最大ID:{node_max_id}, 边数量:{edge_number}, dst最大ID:{edge_max_id}, dst最小ID:{edge_min_id}\n"
        return describe
    
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        """
        x1: src node id
        x2: 0 is src node's edge number, >1 is edge index
        y: dst id  
        x_lable: dst id bin format
        """
        return self.x1[index], self.x2[index], self.original_y[index],self.lable[index]


class MMoEInfoDstNodeClassificationDataset(Dataset):
    """
    用于读取正向边
    """
    def __init__(self, block_size=4, total_bit_number=32,init_num=200, edge_bit_num=32,\
                  start_node_id=0, end_node_id=0, num_relation=1e4) -> None:
        """
        bit_postion: 从低位开始计算
        """
        super().__init__()

        # with open("/remote-home/cs_dsns_tangrenzhi/code/selfLeonard/raw_data/after/node_type.npz", 'rb') as f:
        #     node_type = np.load(f)
        #     node_type = node_type['node_type']

        self.end_node_id = end_node_id
        with open("struct/data/edge_info.npy.npz", 'rb') as f:
            edge_info = np.load(f)
            edge_src = edge_info['edge_src']
            edge_dst = edge_info['edge_dst']

        src_id_set = np.unique(edge_src)
        src_id_set = src_id_set[(src_id_set>=start_node_id)]
        # src_id_set = src_id_set[(src_id_set==300)]

        if end_node_id != 0:
            src_id_set = src_id_set[src_id_set<=end_node_id]
        x1_list = []  # 节点ID
        x2_list = []  # 边index
        y_list = []  # 节点ID

        for src_id in tqdm(src_id_set, ascii=True):
            src_index_mask = (edge_src==src_id)
            dst_node_array = edge_dst[src_index_mask]  # 目标节点ID
            edge_number = dst_node_array.shape[0]
            # temp_x1 = [src_id-start_node_id]*(edge_number+1)  # SRC ID 
            temp_x1 = [src_id]*(edge_number+1)  # SRC ID 
            # 如果边的数量已经超过最大num_relation则到此为止
            if end_node_id==0 and len(temp_x1)+len(y_list)>=num_relation:
                self.end_node_id = src_id-1
                break
            x1_list.extend(temp_x1)
            temp_x2 = [i for i in range(1, edge_number+1)]  # DST ID (边ID)
            x2_list.append(0)
            x2_list.extend(temp_x2)
            y_list.append(edge_number)  # 每个节点对应的边数量
            y_list.extend(dst_node_array.tolist()) # DST ID (范围相对较大，且有重复)

        if self.end_node_id == 0:
            self.end_node_id = max(x1_list)

        x1_data_array = np.array(x1_list, dtype=np.int32)
        x2_data_array = np.array(x2_list, dtype=np.int32)
        y_data_array = np.array(y_list, dtype=np.int32)  #把DST ID按照 SRC ID类似处理

        label = toBinarayCode(y_data_array, total_bit_number=32, block_size=4, is_add_base=False)  # 分类数量=2^4=16
        # _x_label = numToBinarArrayWithWidth(y_data_array, width=edge_bit_num)
        self.lable = label
        _x1 = toBinarayCode(x1_data_array, total_bit_number, block_size=block_size)
        _x2 = toBinarayCode(x2_data_array, total_bit_number, block_size=block_size)
        self.x1 = torch.from_numpy(_x1)
        self.x2 = torch.from_numpy(_x2)
        
        self.original_y = torch.from_numpy(y_data_array).long()

        self.y = torch.from_numpy(y_data_array)
        self.len = self.y.size(0)


    def datasetDescribe(self):
        node_max_id = self.original_x1.max().item()
        edge_number = self.y.size(0)
        edge_max_id = self.y.max().item()
        edge_min_id = self.y.min().item()
        describe = f"节点最大ID:{node_max_id}, 边数量:{edge_number}, dst最大ID:{edge_max_id}, dst最小ID:{edge_min_id}\n"
        return describe
    
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        """
        x1: src node id
        x2: 0 is src node's edge number, >1 is edge index
        y: dst id  
        x_lable: dst id bin format
        """
        return self.x1[index], self.x2[index], self.y[index],self.lable[index]



if __name__ == "__main__":
    total_bit_number = (32, 32)
    block_size = (4, 4)
    embedding_dim = (64, 64)
    hidden_size = (64, 64)
    num_layers = (2, 2)
    start_node_id, end_node_id = 0, 3000 # 当前数据集的ID最大为42999
    edge_bit_num = 18  # 一般不需改变
    train_dataset = MMoEInfoDstNodeDataset(block_size=block_size, total_bit_number=total_bit_number,\
                                              edge_bit_num=edge_bit_num, start_node_id=start_node_id, end_node_id=end_node_id)
    