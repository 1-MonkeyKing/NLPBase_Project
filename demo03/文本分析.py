"""
案例:
    演示 文本分析的常见操作.

文本分析的作用:
    帮助我们理解数据语料, 快速检查出语料中可能存在的问题.
    例如:
        数据质量类:        错别字, 语法错误, 重复内容, 缺失值, 噪声数据...
        分布不均衡问题:    标签分布不均, 句子长度不同...

文本分析的方式:
    1. 标签的数量分布
    2. 句子长度分布
    3. 词频统计和关键字词云
"""

# 导包
import jieba                            # 分词
import seaborn as sns                   # 画图
import pandas as pd                     # 数据处理包
import matplotlib.pyplot as plt         # 画图包，推荐使用
from itertools import chain             # 迭代器工具
import jieba.posseg as pseg             # 词性标注包
from wordcloud import WordCloud         # 词云包
from itertools import chain             #


# 解决中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']          # 如果是Mac本, 可以换成: 'Arial Unicode MS'
plt.rcParams['axes.unicode_minus'] = False

# 实现1 ：训练集和测试集 标签分布 的可视化统计
def dm01_label_sns_countplot():
    # 1、设置 538 风格（不做也行）
    plt.style.use("fivethirtyeight")

    # 2、读取训练集和 测试集
    """
    参数1：文件路径            参数2：列分隔符（csv文件用, 而tsv文件用的\t）
    """
    train_data = pd.read_csv("data/train.tsv",sep="\t")
    dev_data = pd.read_csv("data/dev.tsv",sep="\t")
    # print(train_data.head())

    # 3、统计训练集标签的 0（负样本）和1（正样本）的数量，并且可视化（采用计数柱状图）
    """
    参数1：x轴标签    参数2：数据集     参数3：用于分组的分类变量      # 参数4：是否显示图例（默认为True）
    """
    sns.countplot(x="label",data=train_data,hue="label",legend=False)
    plt.title("train_label")    # 设置标题
    plt.tight_layout()          # 紧凑布局
    plt.show()

    # 4、统计测试集标签的 0（负样本）和1（正样本）的数量，并且可视化（采用计数柱状图）
    sns.countplot(x="label", data=dev_data, hue="label", legend=False)
    plt.title("dev_label")  # 设置标题
    plt.tight_layout()  # 紧凑布局
    plt.show()


# 实现2 ：训练集和测试集的 句子长度分布的 可视化统计
def dm02_len_sns_distplot():
    # 1、读取训练集和测试集
    train_data = pd.read_csv("data/train.tsv",sep="\t")
    dev_data = pd.read_csv("data/dev.tsv", sep="\t")

    # 2、计算训练集每个句子的长度
    # 思路1： train_data["sentence_length"] = list(map(函数对象的功能（获取句子的长度），句子))
    train_data["sentence_length"] = list(map(lambda x:len(x),train_data["sentence"]))
    dev_data["sentence_length"] = list(map(lambda x:len(x),dev_data["sentence"]))
    # 思路2：train_data["sentence_length"] = train_data["sentence"].apply(lambda x:len(x))
    #print(train_data.head())

    # 3、绘制训练集的句子长度分布
    # 图一：计数柱状图
    sns.countplot(x="sentence_length",data=train_data)
    plt.title("训练集的句子长度分布计数柱状图")
    plt.xticks([])      # 隐藏x轴的刻度显示
    plt.show()
    # 图二：密度曲线图
    # 参数3 是加上一个曲线
    sns.histplot(x="sentence_length",data=train_data,kde=True)
    plt.title("训练集的句子长度分布密度曲线图")
    plt.show()

    # 4、绘制测试集的句子长度分布
    # 图一：计数柱状图
    sns.countplot(x="sentence_length", data=dev_data)
    plt.title("测试集的句子长度分布计数柱状图")
    plt.xticks([])  # 隐藏x轴的刻度显示
    plt.show()
    # 图二：密度曲线图
    # 参数3 是加上一个曲线
    sns.histplot(x="sentence_length", data=dev_data, kde=True)
    plt.title("测试集的句子长度分布密度曲线图")
    plt.show()


# 实现3 ：训练集和验证集样本长度散点图
def dm03_sns_stripplot():
    # 1、设置 538 风格（不做也行）
    plt.style.use("fivethirtyeight")

    # 2、读取训练集和 测试集
    train_data = pd.read_csv("data/train.tsv", sep="\t")
    dev_data = pd.read_csv("data/dev.tsv", sep="\t")

    # 3 获取 训练集 数据长度列：train_data['sentence_length'] = list(map(lambda x:len(x) , ...))
    train_data['sentence_length'] = list(map(lambda x: len(x), train_data['sentence']))

    # 4 获取 测试集 数据长度列：dev_data['sentence_length'] = list(map(lambda x:len(x) , ...))
    dev_data['sentence_length'] = list(map(lambda x: len(x), dev_data['sentence']))

    # 5、统计正负样本散点分布
    # 训练集
    # 参1：x轴标签 参2：y轴标签 参3：数据集  参4：用于分组
    sns.stripplot(x="label",y="sentence_length",data=train_data,hue="label")
    plt.title("训练集正负样本长度散点图")
    plt.show()
    # 测试集
    # 参1：x轴标签 参2：y轴标签 参3：数据集    参4：用于分组
    sns.stripplot(x="label",y="sentence_length",data=dev_data,hue="label")
    plt.title("测试集正负样本长度散点图")
    plt.show()


# 实现4 ：训练集和验证集获取词汇总数统计
def dm04_cal_wordcount():
    # 1、读取训练集和 测试集
    train_data = pd.read_csv("data/train.tsv", sep="\t")
    dev_data = pd.read_csv("data/dev.tsv", sep="\t")

    #2、统计训练集的 词汇总数（去重之后）
    train_vocab = set(chain(*map(lambda x:jieba.lcut(x),train_data["sentence"])))
    print(f"训练集共包含不同词汇总数：{len(train_vocab)}")

    # 3、统计测试集的 词汇总数（去重之后）
    dev_vocab = set(chain(*map(lambda x: jieba.lcut(x), dev_data["sentence"])))
    print(f"测试集共包含不同词汇总数：{len(dev_vocab)}")



# 实现5 ：训练集和测试集的 高频形容词词云
# 实现5.1 ：获取文本中的形容词列表
def get_a_list(text):
    # 1、定义空列表，用于存储文本中的形容词
    a_list = []

    # 2、使用jieba的词性标记功能，切分文本，并遍历获取每个词
    for value in pseg.lcut(text):   # text="一个句子"
        # print(f"value:{value}")         # 词 词性
        # print(f"value.word:{value.word}")         # 词
        # print(f"value.flag:{value.flag}")         # 词性
        # 3、判断词性，是否是形容词，如果是，就添加到列表中
        if value.flag =="a":
            a_list.append(value.word)

    return a_list

# 实现5.2 ：根据词列表产生词云图
def get_word_cloud(keywords_list):
    # 1、实例化词云生成器，设置字体路径，最大显示数量，背景色...
    wordcloud = WordCloud(
        font_path="data/SimHei.ttf",        # 字体
        max_words=100,                      # 最大显示数量
        background_color="white"            # 背景色
    )

    # 2、将关键词列表转换成 空格分割的字符串，适配：词云输入格式
    keywords_str = " ".join(keywords_list)

    #3、根据关键词字符串，生成词云
    wordcloud.generate(keywords_str)

    #4、配置并显示词云图像
    # 4.1 创建新的绘图窗口
    plt.figure()
    # 4.2 生成词云（绘制图像）
    # 参数1：生成词云图像的数据，  参数2：设置图像插值方法L：双线性插值
    plt.imshow(wordcloud,interpolation="bilinear")
    # 4.3 隐藏坐标轴
    plt.axis("off")
    # 4.4 显示图
    plt.show()

# 5.3 实现：训练集和测试集的 高频形容词词云
def word_cloud():
    # 场景一：处理训练集的正样本
    # 1、读取训练集
    train_data = pd.read_csv("data/train.tsv", sep="\t")
    # 2、处理 训练集的正样本（标签为1的样本）->生成词云
     # 2.1 筛选label=1的样本，并提取句子列
     # train_data[train_data["label"] == 1] 执行后，会筛选出所有 label = 1 的行，并保留原来的两列：sentence 和 label
    p_train_data = train_data[train_data["label"] == 1]["sentence"]
     # 2.2 对每个正样本句子中提取形容词，并合并成一个完整的形容词列表
    p_a_train_vocab = chain(*map(lambda x:get_a_list(x),p_train_data))      #p_a_train_vocab现在还是一个对象  # [词1，词2...]
    # 2.3 调用词云函数，根据形容词列表绘制词云
    get_word_cloud(p_a_train_vocab)

    # 分隔符
    print('*' * 60 )

    # 场景二：处理训练集的负样本-和上面一样的，将label==1改成label==0



if __name__ == "__main__":
    # 测试训练集和测试集分布的可视化
    # dm01_label_sns_countplot()

    # 测试训练集和测试集 句子长度的分布
    # dm02_len_sns_distplot()

    # 训练集和验证集样本长度散点图
    # dm03_sns_stripplot()

    # 测试词汇总数
    # dm04_cal_wordcount()

    #get_a_list("酒店的装修比较陈旧，房间的隔音，主要是卫生间的隔音非常差，只能算是一般的")
    word_cloud()