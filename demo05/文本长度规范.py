"""
案例：
    演示文本长度规范案例。

文本长度规范解释：

    概述：
        一般模型的输入需要等尺寸大小的矩阵，所以需要对超长文本做截断，对不足文本进行补齐。

    实现方式：

        方式1：第三方包
            tensorflow#sequence

        方式2：纯Python基础代码实现
"""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# 导包
from tensorflow.keras.preprocessing import sequence

# 定义遍历，记录：截断补齐长度参数
cutlen = 10     # 实际开发中，根据语料库的句子长度分布来自定义

# 实现：对输入的文本张量进行截断和补齐 - 第三方库
def padding(x_train):
    # 参1：待处理的文本张量   # 参2：最大长度   # 参3：截断策略，如果是“pre(默认)”->从序列前端截取，“post”->从序列后端进行提取
    # #参4：填充策略，如果是“pre(默认)”->从序列前端补齐，“post”->从序列后端进行补齐
    return sequence.pad_sequences(x_train,maxlen=cutlen,truncating = "pre",padding="pre")

# 实现：对输入的文本张量进行补齐和截断 - 不使用第三方库，采用纯Python代码
def padding_custom(x_train):
    # 1 定义变量，记录初始化列表
    list1=[]
    # 2 遍历语料库，获取到每一个句子
    for sentence in x_train:        # sentence 是每一个句子：如[1, 23, 5, 32, 55, 63, 2, 21, 78, 32, 23, 1]、[2, 32, 1, 23, 1]
        # 3 处理超长文本，截断维度，保留前cutlen个元素
        if len(sentence) > cutlen:
            # 长度超了，就截断，并且添加到初始列表
            list1.append(sentence[:cutlen])

        # 4 处理短序列
        else:
            # 4.1 计算需要补齐 0 的个数
            padding_len = cutlen-len(sentence)
            # 4.2 创建补齐的列表，并添加到初始列表中
            list1.append(sentence + [0]*padding_len)

    # 5 返回处理后的列表
    return list1

if __name__ == "__main__":
    # 记录文本张量
    x_train = [
        [1, 23, 5, 32, 55, 63, 2, 21, 78, 32, 23, 1],
        [2, 32, 1, 23, 1]
    ]
    # 调用上述函数，实现文本的截断和补齐
    result = padding(x_train)
    # result = padding_custom(x_train)
    # 结果输出
    print(f"result:{result}")