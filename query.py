import numpy as np
from queue import Queue
import time
from models import MMoE
import torch
from datasets import toBinaryList, binary_tensor_to_decimal
import typing
import functools
from collections import defaultdict
from torch.cuda.amp import autocast
from tqdm import tqdm


class QueryModel:
    """
    查询模型构建
    """
    def __init__(self, device="cuda:0") -> None:
        self.forward_model_dict = {}
        self.reverse_model = None
        self.model_stream_dict = {}
        self.forward_node_range_list = []  # 正向节点ID范围
        self.process_node_child_num = None  # Process节点的子节点数量, 一般用于正向遍历中
        self.device = device
        self.edge_bit_num = 18
        self.process_min_id = -1  # 当ID不在此范围内时不具备正向查询条件
        self.process_max_id = -1
        self.loadForwardModel()
        self.loadReverseModel()
        self.loadProcessChildNum()
        self.initModelStream()

        base_list = [i*(2**self.block_size) for i in range(self.block_number)]
        self.base_array = np.array(base_list).reshape(1, -1)



    def initModelStream(self):
        """
        加载并行流
        """
        print("init cuda stream...")
        for (min_node_id, max_node_id) in self.forward_model_dict.keys():
            node_range = (min_node_id, max_node_id)
            self.model_stream_dict[node_range] = torch.cuda.Stream()
        self.model_stream_dict['reverse'] = torch.cuda.Stream()

    def loadProcessChildNum(self):
        """
        加载Process node 子节点数量(边数量)
        """
        print("load process node child number...")

        self.process_node_child_num = np.load("struct/models/0-42999_float16/child_number.npz")['child_num']

    def loadForwardModel(self):
        print("load forward models...")

        forward_model_param_path = 'struct/models/0-42999_float16/0-42999.pth'
        forward_model_config_path = 'struct/models/0-42999_float16/0-42999.config'
        model_param_dict = torch.load(forward_model_param_path)
        model_config_dict = torch.load(forward_model_config_path)
        
        for node_range in model_param_dict.keys():
            temp_list = node_range.split("-")
            min_node_id = int(temp_list[0])
            max_node_id = int(temp_list[1])
            model_param = model_param_dict[node_range]
            config = model_config_dict[node_range]
            total_bit_number = config['total_bit_number']
            block_size = config['block_size']
            embedding_dim = config['embedding_dim']
            hidden_size = config['hidden_size']
            num_layers = config['num_layers']
            start_node_id = config['start_node_id']
            end_node_id = config['end_node_id']
            edge_bit_num = config['edge_bit_num']
            num_experts = config['num_experts']
            task_out_dim = config['task_out_dim']
            expert_out_dim = config['expert_out_dim']
            model = MMoE(total_bit_number=total_bit_number, block_size=block_size, \
                                                    embedding_dim=embedding_dim, hidden_size=hidden_size ,
                                                    num_layers = num_layers, task_out_dim_list=task_out_dim,
                                                    num_experts=num_experts, expert_out_dim=expert_out_dim,device=self.device)
            model.load_state_dict(state_dict=model_param)
            model.to(self.device)
            model.eval()
            model.half()
            self.forward_model_dict[(min_node_id, max_node_id)] = model
            self.forward_node_range_list.append((min_node_id, max_node_id))
            self.total_bit_number = total_bit_number[0]
            self.block_size = block_size[0]
            self.block_number = total_bit_number[0]//block_size[0]
            self.edge_bit_num = edge_bit_num
        _id_list = []
        for min_id, max_id in self.forward_model_dict.keys():
            _id_list.append(min_id)
            _id_list.append(max_id)

        self.process_min_id = min(_id_list)
        self.process_max_id = max(_id_list)
        print(f"process id range: ({self.process_min_id}, {self.process_max_id})")

    def isProcessId(self, node_id: int):
        return self.process_min_id<= node_id <= self.process_max_id
        pass

    def loadReverseModel(self):
        print('load reverse model')
        config = torch.load('struct/models/0-42999_float16/_RE_MMOE(0-189764)_(32, 32)_(4, 4)_(128, 128)_20250414_011917__893186_1.0000.config')
        model_param = torch.load('struct/models/0-42999_float16/_RE_MMOE(0-189764)_(32, 32)_(4, 4)_(128, 128)_20250414_011917__893186_1.0000.pth')
        total_bit_number = config['total_bit_number']
        block_size = config['block_size']
        embedding_dim = config['embedding_dim']
        hidden_size = config['hidden_size']
        num_layers = config['num_layers']
        edge_bit_num = config['edge_bit_num']
        num_experts = config['num_experts']
        task_out_dim = config['task_out_dim']
        expert_out_dim = config['expert_out_dim']
        model = MMoE(total_bit_number=total_bit_number, block_size=block_size, \
                                                embedding_dim=embedding_dim, hidden_size=hidden_size ,
                                                num_layers = num_layers, task_out_dim_list=task_out_dim,
                                                num_experts=num_experts, expert_out_dim=expert_out_dim,device=self.device)
        model.load_state_dict(state_dict=model_param)
        model.to(self.device)
        model.eval()
        model.half()
        self.reverse_model = model

    def toModelInputToMultiNumber(self, number_list: int):
        """
        将多个整数转化为模型输入
        """
        x_arr = np.array(number_list, dtype=">u4")[:, None]
        bytes_view = x_arr.view(np.uint8)  # shape (batch_size, 4)
        bit_array = np.unpackbits(bytes_view, axis=1)   # shape (batch_size, 32)
        # bit_array = bit_array[:, -self.total_bit_number:]           # 保留低位或高位，看需求
        bit_array = bit_array.reshape(-1, self.block_number, self.block_size)
        powers = 2 ** np.arange(self.block_size - 1, -1, -1)
        powers = powers.reshape(-1,1)
        block_array = np.dot(bit_array, powers)
        res_array = np.squeeze(block_array)
        res_array = res_array + self.base_array
        return res_array
    
    def forwardNodeInNodeRange(self, node_id: int):
        """
        正向遍历中, ID处于那一个现有模型范围
        """
        for node_range in self.forward_node_range_list:
            if node_range[0]<= node_id <= node_range[1]:
                return node_range

    def generateNodeQueryKey(self, node_id: int):
        """
        根据ID和对应的子节点数量生成所有的查询key pair
        """
        child_num = self.process_node_child_num[node_id]
        id_number_list = [node_id] + [i for i in range(1, child_num+1)]
        all_array = self.toModelInputToMultiNumber(id_number_list)
        key_1_array = all_array[0:1,:]
        key_1_array = np.repeat(key_1_array, child_num, axis=0)
        key_2_array = all_array[1:,:]
        return key_1_array, key_2_array
    
    @torch.inference_mode()
    def query(self, node_id_list: list, query_index: list):
        """
        将输入按照节点ID进行分组
        将所有数据转化为模型输入格式
        合并数据并返回
        """
        group_data = defaultdict(list)
        for node_id, index in zip(node_id_list, query_index):
            # 根据起始ID和子节点数量生成所有的输入数据
            node_range = self.forwardNodeInNodeRange(node_id)
            key_1_array, key_2_array = self.generateNodeQueryKey(node_id=node_id)
            index_array = np.empty((key_1_array.shape[0], 1), dtype=np.uint32)
            index_array.fill(index)
            all_data_array = np.concatenate((index_array, key_1_array, key_2_array), axis=1)
            group_data[node_range].append(all_data_array)
        
        dst_id_tensor_list = []
        index_array_list = []
        for node_range in self.forward_model_dict.keys():
            if node_range not in group_data.keys():
                continue
            # 合并单个数据
            all_data_array = np.concatenate(group_data[node_range], axis=0)
            index_array, key_1_array, key_2_array = all_data_array[:,:1], all_data_array[:, 1:9], all_data_array[:, 9:]
            key_1_tensor = torch.from_numpy(key_1_array).long().to(self.device)
            key_2_tensor = torch.from_numpy(key_2_array).long().to(self.device)
            dst_id_tensor = torch.empty(key_1_tensor.size(0), dtype=torch.int32).to(self.device)
            with torch.cuda.stream(self.model_stream_dict[node_range]):
                with autocast():
                    temp_res =self.forward_model_dict[node_range](key_1_tensor, key_2_tensor)
                probabilities = torch.sigmoid(temp_res)
                final_res = torch.zeros_like(probabilities)
                final_res[probabilities>0.5] = 1
                final_res = binary_tensor_to_decimal(final_res, self.device)
                dst_id_tensor.copy_(final_res)
            dst_id_tensor_list.append(dst_id_tensor)
            index_array_list.append(index_array)

        torch.cuda.synchronize(self.device)

        dst_id_tensor = torch.cat(dst_id_tensor_list, dim=0)
        index_array = np.concatenate(index_array_list, axis=0)
        index_array = index_array.flatten()
        return dst_id_tensor, index_array

    
        pass

    def queryForwardtTaverse(self, start_node_id: list, node_number=-1):
        """
        通过一个或多个节点ID前向遍历
        """
        # 
        # index = [i for i in range(len(start_node_id))]
        # dst_id_tensor, index_array = self.query(start_node_id, index)
        start_time = time.time()

        node_id_list = []
        index_list = []
        res_node_dict = defaultdict(set)
        for index, start_node in enumerate(start_node_id):
            if self.isProcessId(start_node):
                node_id_list.append(start_node)
                index_list.append(index)
                res_node_dict[start_node].add(start_node)
        
        while True:
            if len(node_id_list)==0:
                break
            dst_id_tensor, index_array = self.query(node_id_list, index_list)
            dst_id_array = dst_id_tensor.cpu().numpy()
            node_id_list.clear()
            index_list.clear()
            index_set_array = np.unique(index_array)
            for index in index_set_array:
                index_value = index.item()
                res_key = start_node_id[index_value]
                mask = index_array==index
                dst_id_temp_array = dst_id_array[mask]
                dst_id_set_array = np.unique(dst_id_temp_array)
                dst_id_set = set(dst_id_set_array)
                next_epoch_node_set = set(filter(lambda x: x not in res_node_dict[res_key], dst_id_set))
                res_node_dict[res_key].update(dst_id_set)
                if node_number < 0 or len(res_node_dict[res_key])<node_number:
                    dst_id_list = list(filter(lambda x:self.isProcessId(x), next_epoch_node_set))  # 将process_id再进行查询
                    if len(dst_id_list) > 0:
                        node_id_list.extend(dst_id_list)
                        index_list.extend([index_value]*len(dst_id_list))
        end_time = time.time()
        c_time = end_time - start_time
        node_number = [len(node_set) for node_set in res_node_dict.values()]
        print(f"查找时间:{c_time:0.4f}, 节点数量:{sum(node_number)}")
        return res_node_dict
            


def leonard(start_node_list: list):
    """
    从某个节点开始, 进行广度遍历后的n个节点
    """
    with open("struct/data/edge_info.npy.npz", 'rb') as f:
        edge_info = np.load(f)
        edge_src = edge_info['edge_src']
        edge_dst = edge_info['edge_dst']
    
    view_node_queue = Queue()
    res_node_set = set()
    start_time = time.time()
    for node_id in start_node_list:
        view_node_queue.put(node_id)
    view_node_number = 0
    while not view_node_queue.empty():
        node_id = view_node_queue.get()
        if node_id in res_node_set:
            continue
        else:
            res_node_set.add(node_id)
            view_node_number += 1
            print(f"\r{len(res_node_set)}   ", end="  ")
            # if view_node_number == node_number:
            #     break
        node_mask = edge_src==node_id
        if np.sum(node_mask) == 0:
            continue
        dst_node_id_array = edge_dst[node_mask]
        dst_node_id_list = np.unique(dst_node_id_array).tolist()
        for dst_node_id in dst_node_id_list:
            view_node_queue.put(dst_node_id)
    end_time = time.time()
    e_time = end_time-start_time
    print(f"查找时间:{e_time:0.4f}, 节点数量:{len(res_node_set)}")





if __name__ == "__main__":
    query_node_id_list = [1,2,3,4,5,9516,9517,9555,16507,16508,16509,23788,23799,24555,30788,35664,35442,37999,39999,40982,41222,42222]
    
    query_node_id_list = [1,42222]

    leonard(start_node_list=query_node_id_list)
    A = QueryModel(device="cuda:1")
    
    # query_node_id_list = [300]

    A.queryForwardtTaverse(query_node_id_list)