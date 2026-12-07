"""
案例：
    演示 n-gram 特征

n-gram介绍：

    概述：
        就是连续的 n 个词/字，把这些连续片段当做1种特征（小词组特征），帮我们分析文本规律。

    分类：
        uni-gram(1-gram)：把每个词/字拆出来
        bi-gram(2-gram)：找连续2个词的组合
        tri-gram(3-gram)：找连续3个词的组合

    目的：
        让计算机更好的理解文本规律。
"""

# 定义遍历，记录：n的值，一般n-gram中的n取2或者3
ngram_range = 2

# 实现：生成n-gram特征、
def create_ngram(input_list):
    pass

if __name__ == "__main__":

    # 定义列表，记录 输入数值
    input_list = [1,3,2,1,5,3]

    # 调用函数生成n-gram特征
    result = create_ngram(input_list)




