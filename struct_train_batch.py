import torch
import torch.nn as nn
import torch.optim as optim
from datasets import MMoEInfoDstNodeDataset, binaryTensorToDecimal
from models import MMoE, calculate_model_size,  loadModel,FocalLoss
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
import os
from datetime import datetime
import time
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
import argparse
current_time = datetime.now().strftime(r"%Y%m%d_%H%M%S")


index = 2
DEVICE = f'cuda:{index}'
torch.cuda.set_device(index)

def costTime(strat_time):
    current_time = time.time() - strat_time
    current_time = current_time/60
    if current_time > 60:
        hour = current_time//60
        mins = current_time - 60*hour
        return f"{int(hour)} hours {mins:0.2f} minutes"
    else:
        return f"{current_time:0.2f} mins"
    
def classAcc(y_true, y_pred):
    num_classes = y_true.size(1)
    class_accuracies = []
    for i in range(num_classes):
        class_true = y_true[:, i]
        class_pred = y_pred[:, i]
        correct = (class_true == class_pred).sum().item()
        total = class_true.size(0)
        accuracy = correct / total
        class_accuracies.append(accuracy)
    class_acc_dict = {}
    # 输出每一类的正确率
    for i, acc in enumerate(class_accuracies):
        class_acc_dict[i] = acc
    return class_acc_dict


def trainWithPretrain(start_id=0, end_id=0):
    experimental_target = """
        修改模型: 加入共享专家和单独专家, 加入batchNormal
                        """
    start_time = time.time()
    num_epochs = 1000000
    total_bit_number = 32
    block_size = 4
    embedding_dim = 128
    hidden_size = 64
    num_layers = 2
    start_node_id, end_node_id = start_id, end_id  # 当前数据集的ID最大为429990
    num_relation = 1e6 + 1e6 # 此参数与end_node_id谁先达到则取谁
    expert_out_dim = 256
    num_experts=8
    task_out_dim = [16]*8  # 每个任务是输出16维，表示2^4有多少种可能值进行分类
    batch_size = int(num_relation//100)
    num_workers = 10
    shuffle = True
    
    # 学习率相关参数
    lr = 0.0018
    # min_lr = 0.00008

    # lr = 0.00003
    min_lr = 0.0000001
    # 无需经常改动
    patience = 5
    factor = 0.8

    # 是否记录数据
    writer = False
    is_save_model = False
    save_model_dir = './struct/models'
    
    
    train_dataset = MMoEInfoDstNodeDataset(block_size=block_size, total_bit_number=total_bit_number,num_relation=num_relation,\
                                            start_node_id=start_node_id, end_node_id=end_node_id)
    end_node_id = train_dataset.end_node_id
    print(f"node_range:{start_node_id}-{end_node_id}")
    # end_node_id需要读取数据之后才能确定
    log_name = f"_MMOE({start_node_id}-{end_node_id})_{total_bit_number}_{block_size}_{current_time}_"
      # 过滤已经预测正确的元素
    # filterRightRecord(train_dataset, 'struct/models/_(0-3000)_(0,1)_(32, 32)_(4, 4)_(64, 64)_20250326_130035_.pth')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, persistent_workers=True)
    train_batch_number = len(train_loader)

    model = MMoE(total_bit_number=total_bit_number, block_size=block_size, \
                                               embedding_dim=embedding_dim, hidden_size=hidden_size ,
                                               num_layers = num_layers, task_out_dim_list=task_out_dim,
                                               num_experts=num_experts, expert_out_dim=expert_out_dim,device=DEVICE).to(DEVICE)
    # 是否加载预训练模型
    # loadModel(model=model, path="struct/models/_MMOE(9516-16508)_(32, 32)_(4, 4)_(128, 128)_20250404_081112__999036_0.9995.pth", device=DEVICE)
    mode_size_str = calculate_model_size(model)
    if writer:
    # 注释后不使用tensorboard记录训练数据
        # writer = SummaryWriter(f"./tensorboard_data/{log_name}")
        writer = SummaryWriter(f'./tensorboard_data/_MMOE_({start_node_id}-{end_node_id})')
        experimental_escription = f"{start_node_id}-{end_node_id}, 数字位数:{total_bit_number},"\
            f"块大小:{block_size},嵌入维度:{embedding_dim} hidden_size:{hidden_size} batch_size:{batch_size} "\
        f"数据描述：{train_dataset.datasetDescribe()}"
        writer.add_text("experimental_description", f" {experimental_escription}, {mode_size_str}", global_step=0)
    # 初始化损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=patience, factor=factor, min_lr=min_lr)
    model.train()
    scaler = GradScaler()

    best_item_acc = 0.9
    history_file = None
    for epoch in range(num_epochs):
        sum_loss = 0.0
        out_x_list = []
        y_list = []
        lable_list = []
        index = 1
        for x1, x2, y, lable in train_loader:
            optimizer.zero_grad()
            # 前向传播
            x1 = x1.to(DEVICE)
            x2 = x2.to(DEVICE)
            lable = lable.to(DEVICE)
            with autocast():
                # [batch_size, bit_num]
                out_x = model(x1, x2)
                out_x = out_x.view(out_x.size(0), -1, lable.size(1))
                loss = criterion(out_x, lable)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lable_list.append(lable)
            sum_loss += loss.item()
            out_x_list.append(out_x)
            # y_list.append(y)
            index += 1
            print(f"\r{index}\{train_batch_number} {loss.item():0.4f}", end="   ")
        
        # 实际二进制标签
        label_tensor = torch.cat(lable_list, dim=0)
        # 实际二进制输出
        out_x = torch.cat(out_x_list, dim=0)
        predict = torch.argmax(out_x, dim=1)

        # 二进制正确
        binary_right_number = torch.sum(label_tensor==predict)
        if isinstance(scheduler, CosineAnnealingLR):
            scheduler.step()
        elif isinstance(scheduler, ReduceLROnPlateau):
            # 以二进制位数正确数量作为衡量
            scheduler.step(binary_right_number)  

        binary_all_number = label_tensor.numel()
        bin_acc = binary_right_number/binary_all_number
        class_acc_dict = classAcc(label_tensor, predict)
        # 按数据数量计算正确率
        item_total_number = label_tensor.size(0)
        item_right_number = torch.sum(torch.sum(label_tensor==predict, -1) == label_tensor.size(1))
        item_acc = item_right_number/item_total_number

        avg_loss = sum_loss/train_batch_number
        cost_time_str = costTime(start_time)
        current_lr = optimizer.param_groups[0]['lr']
        print(f'\rEpoch [{epoch + 1}/{num_epochs}], right: [{item_right_number}/{item_total_number}] bin_acc: [{item_acc:0.4f},{bin_acc:.4f}] Loss: {avg_loss:.4f}  best_item_acc:{best_item_acc:0.4f} lr:{current_lr:.10g} cost time:{cost_time_str}')
        if writer:
            writer.add_scalar("_1_data/loss", avg_loss, global_step=epoch)
            # writer.add_scalar("_1_data/2_right_number", binary_right_number, global_step=epoch)
            # writer.add_scalar("_1_data/2_acc", bin_acc, global_step=epoch)
            writer.add_scalar("_1_data/10_right_number", item_right_number, global_step=epoch)
            writer.add_scalar("_1_data/10_error_number", item_total_number-item_right_number, global_step=epoch)
            writer.add_scalar("_1_data/10_acc", item_acc, global_step=epoch)
            for class_index, acc in class_acc_dict.items():
                writer.add_scalar(f"_2_class_acc/{class_index}", acc, global_step=epoch)
        if item_acc>best_item_acc:
            best_item_acc = item_acc
            if is_save_model:
                config = {"total_bit_number":total_bit_number, "block_size":block_size, "embedding_dim":embedding_dim, "hidden_size":hidden_size,
                        "num_layers":num_layers,"expert_out_dim":expert_out_dim, 'num_experts':num_experts,"task_out_dim":task_out_dim,
                        "start_node_id":start_node_id, "end_node_id":end_node_id}
                file_name = f"{save_model_dir}/{log_name}"
                if history_file:
                    os.remove(f"{history_file}.pth")
                    os.remove(f'{history_file}.config')
                file_name_ = f"{file_name}_{int(item_right_number)}_{best_item_acc:0.4f}"
                history_file = file_name_
                torch.save(model.state_dict(), f"{file_name_}.pth")
                torch.save(config,f"{file_name_}.config")
            if best_item_acc >= 0.99:
                return end_node_id
            

if __name__ == "__main__":

    # 模型训练至0.99即可进行下一轮训练，剩下的采用微调的方式达到1.0
    start_node_id = 0
    while True:
        end_node_id = trainWithPretrain(start_id=start_node_id)
        start_node_id = end_node_id + 1
       