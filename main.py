from operator import index

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask

def tuijian_user_item(User):
    # 获取文件数据
    ratings = pd.read_csv('ml-100k/u.data',sep=('\t'),names=['user_id', 'item_id', 'rating', 'timestamp'])
    # 创建用户物品矩阵
    user_item_jz = ratings.pivot(index='user_id', columns='item_id', values='rating').fillna(0)
    # 筛选有用的电影id数据
    valid_movie_ids = set(user_item_jz.columns)
    # 计算用户相似度
    user_like = cosine_similarity(user_item_jz)

    def tuijian_movies1(user_id,top_n=5):
        # 找相似的用户
        like_user= np.argsort(user_like[user_id])[::1][1:11]
        # 收集相似用户喜欢电影的列表
        rec={}
        # 分析每个相似用户
        for user in like_user:
            # 找到这个用户喜欢的电影
            like_movies=user_item_jz.iloc[user][user_item_jz.iloc[user]>4].index
            for movie in like_movies:
                if movie not in valid_movie_ids:
                    continue
                try:
                    if user_item_jz[user_id][movie] == 0:
                        rec[movie] = rec.get(movie,0)+1
                except:
                    continue
        return sorted(rec.items(),key=lambda x:x[1],reverse=True)[:top_n]
    return tuijian_movies1(User)

def tuijian_item_user(User):
    ratings = pd.read_csv('ml-100k/u.data',sep=('\t'),names=['user_id', 'item_id', 'rating', 'timestamp'])
    item_user_jz = ratings.pivot(index='item_id', columns='user_id', values='rating').fillna(0)
    valid_movie_id = set(item_user_jz.columns)
    # 计算相似度
    item_like = cosine_similarity(item_user_jz)
    item_like_df = pd.DataFrame(item_like,index = item_like.index,columns=item_like.index)
    def tuijian_movies2(user_id,top_n = 5):
        user_like_movies = ratings[(ratings[user_id]==user_id)&(ratings['ratings']>4)]['item_id']
        # 这个字典用来统计电影推荐分
        rec={}
        for item in user_like_movies:
            # 找出与这个电影相似的前十个电影（排除自己）
            item_like_mv = item_like_df[item].sort_values(ascending=False)[1:11]
            # 获取这些电影的名字以及与当前物品的相似度分数
            for user_item_id,score in item_like_mv.item():
                # 判断一下这个电影用户是否看过
                if not ratings[(['user_id']==user_id)&(ratings['item_id']==user_item_id)].empty:
                    continue
                rec[user_item_id] = rec.get(rec[user_item_id],0) + score
        return sorted(rec.items(),key= lambda x:x[1],reverse = True)[:top_n]
    return tuijian_movies2(User)



