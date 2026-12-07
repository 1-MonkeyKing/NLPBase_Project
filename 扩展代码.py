from itertools import chain
import jieba

# 测试chain函数的用法
def dm_chain():
    # 1、定义两个列表
    list1,list2=[1,2,3],[2,3,4]

    # 2、chain(): 它是"惰性"的，即: 创建chain()对象时，不会立即遍历底层的可迭代对象，只有在实际迭代(例如: 转列表，遍历打印等)时，才会逐个获取元素，节省内存.
    # # 一旦迭代完毕，再次迭代同一个chain对象，不会得到数据，因为: 迭代器的元素已经"耗尽"
    result = chain(list1, list2)
    # print(f'result: {result}')              # <itertools.chain object at 0x000001FACDC8BDF0>
    # print(f'result: {list(result)}')        # [1, 2, 3, 2, 3, 4]

    # chain()函数，有点类似于: list1.extend(list2)
    # list1.extend(list2)
    # print(f'result2: {list1}')

    # # 3、重新定义句子
    # st1 = ["今天天很好","今天天很热"]
    #
    # # 4、对上述的句子进行切词
    # tmp = map(lambda x: jieba.lcut(x),st1)
    # #print(f"tmp:{list(tmp)}")
    # 
    #
    # # 5、用chain函数连接，*的意思是把后面的参数，逐个取出来拼接到前面去
    # result = set(chain(*tmp))  set函数会去重         #result =list(chain(*tmp))的话是不会去重的
    # print(f"result:{result}")

    # 6、合并版
    st1 = ["今天天很好", "今天天很热"]
    result = set(chain(*map(lambda x: jieba.lcut(x),st1)))
    print(f"result:{result}")

# 测试zip函数的用法，功能：合并迭代对象
def dm_zip():
    # 1. 定义两个列表
    list1 = [1, 2, 3, 4, 5, 6]
    list2 = [2, 3, 4]

    # 2. 使用zip()函数，合并：迭代对象。
    result = zip(list1, list2)
    print(f'result: {result}')  # <zip object at 0x000001FACDC8BDF0>

    # 3 把zip对象，转成列表（竖着），查看内容
    print(list(result))             # [(1,2),(2,3),(3,4)] 以短的为主

    # 4. 演示：zip的解包(*) 的用法.

    # 4.1 定义嵌套列表(二维结构)
    list3 = [
        [1, 2, 3],
        [3, 4, 5]
    ]

    # 4.2 不使用解包的zip()调用，会把list3整体当做单个迭代对象处理。
    print(list(zip(list3)))  # [([1, 2, 3],), ([3, 4, 5],)]

    # 4.3 使用解包的zip()调用，会把list3中的元素，逐个取出。
    print(list(zip(*list3)))  # [(1, 3), (2, 4), (3, 5)]




if __name__ == "__main__":
    dm_chain()