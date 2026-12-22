"""
案例：
    演示传统的RNN代码实现

RNN介绍：

    概述：
        Recurrent neural network，循环神经网络，主要处理序列数据相关问题。

        序列数据：后边的数据对前边的数据有依赖。

    分类：

        按照输入和输出划分：

            N vs N：    输入n个，输出n个，适用于：对联，合辙诗词...
            N vs 1：    情感分析，文本分类，意图识别...
            1 vs N：    生成类的任务，看图说话...
            N vs M：    Seq2Seq，机器翻译...       # 用的最多

        按照内部结构划分：

            传统的RNN：
                输入层，隐藏层（词嵌入层，循环网络层），输出层

            LSTM：
                遗忘门，输入门，细胞状态，输出门

            Bi-LSTM：
                针对于语料，从前往后做一次LSTM，从后往前做一次LSTM，然后将两个结果拼接起来。

            GRU：
                重置门，更新门

            Bi-GRU：
                针对于语料，从前往后做一次GRU，从后往前做一次GRU，然后将两个结果拼接起来。
"""

import torch
import torch.nn as nn

# 实现1：演示传统RNN的代码
def dm_rnn_for_base():
    # 1 创建RNN模型
    # 参1：词向量维度（输入维度）    参2：隐藏层维度（输出维度）  参3：隐藏层层数
    rnn = nn.RNN(5,6,1)

    # 2 准备输入数据（即：本次的输入）
    # 参1：句子长度（sequence_length）   参2：批次大小（batch_size）    参3：词向量维度（即：输入维度）
    input = torch.randn(1,3,5)

    # 3 初始化隐藏层（即：上一时间步的隐藏状态）
    # 参1：隐藏层个数   参2：批次大小   参3：隐藏层维度
    h0 = torch.randn(1,3,6)

    # 4 运行RNN模型
    # 本次的输出，本次的隐藏状态 = rnn(本次的输入，上一时间步的隐藏状态)
    output,hn = rnn(input,h0)

    # 5 打印结果
    print(f"output:{output},output.shape:{output.shape}")           # shape:(1,3,6)
    print(f"hidden:{hn},hidden.shape:{hn.shape}")                   # shape:(1,3,6)
    print(f"rnn模型：{rnn}")                                         # RNN(5,6)


# 实现2：演示修改 RNN模型的句子长度
def dm_rnn_for_sequence_length():
    # 1 创建RNN模型
    # 参1：词向量维度（输入维度）    参2：隐藏层维度（输出维度）  参3：隐藏层层数
    rnn = nn.RNN(5,6,1)

    # 2 准备输入数据（即：本次的输入）
    # 参1：句子长度（sequence_length）   参2：批次大小（batch_size）    参3：词向量维度（即：输入维度）
    input = torch.randn(20,3,5)

    # 3 初始化隐藏层（即：上一时间步的隐藏状态）
    # 参1：隐藏层个数   参2：批次大小   参3：隐藏层维度
    h0 = torch.randn(1,3,6)

    # 4 运行RNN模型
    # 本次的输出，本次的隐藏状态 = rnn(本次的输入，上一时间步的隐藏状态)
    output,hn = rnn(input,h0)

    # 5 打印结果
    print(f"output:{output},output.shape:{output.shape}")           # shape:(20,3,6)
    print(f"hidden:{hn},hidden.shape:{hn.shape}")                   # shape:(1,3,6)
    print(f"rnn模型：{rnn}")                                         # RNN(5,6)

# 实现3：演示修改RNN模型隐藏层数
def dm_rnn_for_hidden_layers():
    # 1 创建RNN模型
    # 参1：词向量维度（输入维度）    参2：隐藏层维度（输出维度）  参3：隐藏层层数
    rnn = nn.RNN(5,6,2)

    # 2 准备输入数据（即：本次的输入）
    # 参1：句子长度（sequence_length）   参2：批次大小（batch_size）    参3：词向量维度（即：输入维度）
    input = torch.randn(1,3,5)

    # 3 初始化隐藏层（即：上一时间步的隐藏状态）
    # 参1：隐藏层个数   参2：批次大小   参3：隐藏层维度
    h0 = torch.randn(2,3,6)

    # 4 运行RNN模型
    # 本次的输出，本次的隐藏状态 = rnn(本次的输入，上一时间步的隐藏状态)
    output,hn = rnn(input,h0)

    # 5 打印结果
    print(f"output:{output},output.shape:{output.shape}")           # shape:(1,3,6)
    print(f"hn:{hn},hn.shape:{hn.shape}")                   # shape:(2,3,6)
    print(f"rnn模型：{rnn}")                                         # RNN(5,6,num_layers = 2)


if __name__ == "__main__":
    # 1 测试传统RNN
    #dm_rnn_for_base()

    # 2 测试 修改RNN模型的句子长度
    #dm_rnn_for_sequence_length()

    # 3 测试 修改RNN模型隐藏层数
    dm_rnn_for_hidden_layers()


































