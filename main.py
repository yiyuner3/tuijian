import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask

app = Flask(__name__)

@app.route("/tuijian")
def tuijian():
    # 获取文件数据
    ratings = pd.read_csv('ml-100k/u.data',sep=('\t'),names=['user_id', 'item_id', 'rating', 'timestamp'])
    # 创建用户物品矩阵
    user_item_jz = ratings.pivot(index='user_id', columns='item_id', values='rating').fillna(0)
    # 筛选有用的电影id数据
    valid_movie_ids = set(user_item_jz.columns)
    # 计算用户相似度
    user_like = cosine_similarity(user_item_jz)

    def tuijian_movies(user_id,top_n=5):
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
    return tuijian_movies(2)

if __name__ == '__main__':
    app.run()