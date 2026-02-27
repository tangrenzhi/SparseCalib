import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from tqdm import tqdm
from pathlib import Path

def readSameDirConfig(model_path: str):
    """
    读取模型同一目录下的配置信息
    """
    path = Path(model_path)
    fn = path.stem
    base_dir = path.parent
    config_path = base_dir/(fn+".config")
    model_config = torch.load(config_path)
    return model_config
    pass



def calculate_model_size(model):
    total_params = sum(p.numel() for p in model.parameters())
    size_in_bytes = total_params * 4
    size_in_kb = size_in_bytes / 1024
    size_in_mb = size_in_bytes / (1024 ** 2)
    log_str = f"模型保存后占用空间:{size_in_kb:0.4f} KB {size_in_mb:.4f} MB"
    print(log_str)
    return log_str

def loadModel(model:nn.Module, path: str, is_half=False, device='cuda:0'):
    state_dict = torch.load(path, map_location=device)
    if is_half:
        state_dict = {k: v.half() for k, v in state_dict.items()}
    model.load_state_dict(state_dict=state_dict)

    print("load model pretrain param...")


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        F_loss = alpha_t * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss


class Expert(nn.Module):
    def __init__(self,  embedding_dim: int, input_dim=128, out_dim=128) -> None:
        super().__init__()
        self.linear_trans_layer_1 = nn.Linear(input_dim, 128)
        self.shared_layer = nn.Sequential(
            nn.GELU(),
            nn.Linear(128, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, out_dim),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor):
        x = self.linear_trans_layer_1(x)
        x = self.shared_layer(x)
        return x
    

class Gate(nn.Module):
    def __init__(self, input_dim: int, num_expert: int, droupout=0.0) -> None:
        super().__init__()
        self.gate_layer = nn.Sequential(
            nn.Linear(input_dim, num_expert),
            nn.Softmax(dim=1),
            nn.Dropout(droupout)
        )
    
    def forward(self, x: torch.Tensor):
        x = self.gate_layer(x)
        return x

class Task(nn.Module):
    def __init__(self, in_dim: int, out_dim:int) -> None:
        super().__init__()
        self.last_fcc = nn.Sequential(
            nn.GELU(),
            nn.Linear(in_dim, 128),
            nn.Linear(128, out_dim)
        )
    def forward(self, x: torch.Tensor):
        x = self.last_fcc(x)
        return x


class MMoE(nn.Module):
    def __init__(self, total_bit_number: int, block_size: int, embedding_dim=32, hidden_size=64,\
                  num_layers=2, task_out_dim_list=[1,1,1,1,5,8], expert_out_dim=128, num_experts=5, device="cuda:0") -> None:
        """
        total_bit_number: 嵌入的数值位数
        block_size: 将32块进行切块的每块大小
        embedding_dim: embeddiing层的嵌入维度
        hidden_size: lstm的隐藏层维度
        num_layers: lstm的层数
        task_out_dim_list: 每个任务输出的维度, 决定着每个任务能输出几个bit
        expert_out_dim: 专家网络的输出维度
        num_experts: 专家网络数量
        """
        super().__init__()
        self.expert_out_dim = expert_out_dim
        bidirectional=True
        num_tasks = len(task_out_dim_list)

        block_number = total_bit_number//block_size  # block数量  决定了建立多少个block  
        embedding_row = block_number * (2**block_size)  # 嵌入向量表格的行数

        self.number_embeddind = nn.Embedding(embedding_row, embedding_dim=embedding_dim)


        nn.init.uniform_(self.number_embeddind.weight)


        self.batch_normal = nn.BatchNorm1d(block_number)
        self.lstm = nn.LSTM(input_size=embedding_dim+embedding_dim, hidden_size=hidden_size, batch_first=True,bidirectional=bidirectional ,num_layers=num_layers)
        lstm_output_dim = hidden_size
        if bidirectional:
            lstm_output_dim = 2*lstm_output_dim
        expert_dim = embedding_dim*2
        num_gates= num_tasks # 门控数量与任务相同

        num_share_experts = 2
        # 接收lstm输出
        self.experts = nn.ModuleList([Expert(embedding_dim=expert_dim, input_dim=lstm_output_dim, out_dim=expert_out_dim) for i in range(num_experts)])
        self.experts_share = nn.ModuleList([Expert(embedding_dim=expert_dim, input_dim=lstm_output_dim, out_dim=expert_out_dim) for i in range(num_share_experts)])
        
        self.gates = nn.ModuleList([Gate(input_dim=lstm_output_dim, num_expert=num_experts) for i in range(num_gates)])
        
        self.task_layer = nn.ModuleList([Task(in_dim=expert_out_dim, out_dim=task_out_dim_list[i]) for i in range(num_tasks)])


    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        batch_size = x1.size(0)
        x = torch.cat((x1, x2), dim=0)
        x = self.number_embeddind(x)
        x1 = x[:batch_size,...]
        x2 = x[batch_size:,...]
        x = torch.cat((x1,x2), dim=-1)
        x = self.batch_normal(x)
        output, _ = self.lstm(x)
        x = output[:,-1, :]

        experts_outputs = [expert(x) for expert in self.experts]
        experts_outputs = torch.stack(experts_outputs, dim=1)  # [batch_size, num_expert, embedding_dim]

        experts_share_outputs = [expert(x) for expert in self.experts_share]
        experts_share_outputs = torch.stack(experts_share_outputs, dim=1)


        final_outputs = []
        for i, gate in enumerate(self.gates):
            gate_weight = gate(x) # [batch_size, num_tasks]
            mask = gate_weight>0.1
            gate_weight = gate_weight*mask.float()
            weight_output = experts_outputs*gate_weight.unsqueeze(-1)
            weight_output = torch.concat((weight_output, experts_share_outputs), dim=1)
            combined_output = torch.sum(weight_output, dim=1)
            task_output = self.task_layer[i](combined_output)
            final_outputs.append(task_output)
        return torch.cat(final_outputs, dim=1)


    def freezeExtraExpertsParameter(self, is_freeze=True):
        if is_freeze:
            for param in self.experts_extra.parameters():
                param.requires_grad = False
                param.fill_(0)
        else:
            for param in self.experts_extra.parameters():
                param.requires_grad = True 

    def freezeParameterWithoutExtraExperts(self, is_freeze=True):
        if is_freeze:
            for name, param in self.named_parameters():
                if "experts_extra" not in name:
                    param.requires_grad = False
        else:
            for name, param in self.named_parameters():
                if "experts_extra" not in name:
                    param.requires_grad = True   
        pass


def computeCombineParamSize():
    """
    计算模型的float16类型存储大小并保存为单个文件
    还没有考虑配置文件(请注意)
    """
    base_path = 'struct/models'
    dir_name_list = ['0-9515', '9516-16508','16509-23701','23702-30709','30710-37840','37841-40980','40981-42999']
    all_state_dict = {}
    for dn in dir_name_list:
        root_path = os.path.join(base_path, dn)
        model_name = list(filter(lambda x: '.pth' in x, os.listdir(root_path)))[0]
        ab_path = os.path.join(root_path, model_name)
        state_dict = torch.load(ab_path, map_location='cpu')
        state_dict = {k: v.half() for k, v in state_dict.items()}
        all_state_dict[dn] = state_dict
    torch.save(all_state_dict, os.path.join('struct/models/0-42999_float16', '0-42999.pth'))

def conbineConfigFile():
    """
    计算模型的float16类型存储大小并保存为单个文件
    还没有考虑配置文件(请注意)
    """
    base_path = 'struct/models'
    dir_name_list = ['0-9515', '9516-16508','16509-23701','23702-30709','30710-37840','37841-40980','40981-42999']
    all_state_dict = {}
    for dn in dir_name_list:
        root_path = os.path.join(base_path, dn)
        config_name = list(filter(lambda x: '.config' in x, os.listdir(root_path)))[0]
        ab_path = os.path.join(root_path, config_name)
        state_dict = torch.load(ab_path)
        all_state_dict[dn] = state_dict
    torch.save(all_state_dict, os.path.join('struct/models/0-42999_float16', '0-42999.config'))

# conbineConfigFile()

@torch.inference_mode()
def checkModelReasoningTime():
    """
    检测模型推理一次所需要的时间
    """
    from torch.cuda.amp import GradScaler, autocast
    import time
    total_bit_number = (32, 32)
    block_size = (4, 4)
    embedding_dim = (128, 128)
    hidden_size = 64
    num_layers = 2
    task_out_dim=[3,3,2,1,1,1,1,1,1,1,1,1,1]
    num_experts=8    
    expert_out_dim=256
    DEVICE = 'cuda:2'
    torch.cuda.set_device(2)
    model = MMoE(total_bit_number=total_bit_number, block_size=block_size, \
                                               embedding_dim=embedding_dim, hidden_size=hidden_size ,
                                               num_layers = num_layers, task_out_dim_list=task_out_dim,
                                               num_experts=num_experts, expert_out_dim=expert_out_dim,device=DEVICE).to(DEVICE)
    model.to(DEVICE)
    model.eval()
    model.half()
    num = 20000  # 总节点数量
    # 查询关系数量
    epochs = 20000
    
    key1 = torch.randint(0,127, (num//epochs, 8), dtype=torch.long).to(DEVICE)
    key2 = torch.randint(0,127, (num//epochs, 8), dtype=torch.long).to(DEVICE)
    time_list = []
    with torch.no_grad():
        with autocast():
            for epoch in tqdm(range(epochs)):
                start_time = time.time()
                y = model(key1, key2)
                end_time = time.time()
                c_time = end_time - start_time
                time_list.append(c_time)
        sum_time = sum(time_list)
        epoch_time = sum_time/len(time_list)
        print(f"推理时间: {sum_time: 0.4f} epoch time: {epoch_time:0.4f}")

if __name__ == "__main__":
    checkModelReasoningTime()
    # computeCombineParamSize()
    # model.to(device)
    # x1 = torch.LongTensor([[2,4,5,4,6,7,4,6],[2,4,5,4,6,7,4,6]]).to(device)
    # x2 = torch.LongTensor([[2,4,5,4,6,7,4,6],[2,4,5,4,6,7,4,6]]).to(device)
    # c = model(x1, x2)
    pass