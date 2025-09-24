import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

ratings = pd.read_csv('ml-100k/u.data',sep=('\t'),names=['user_id', 'item_id', 'rating', 'timestamp'])

user_item_jz = ratings.pivot(index='user_id', columns='item_id', values='rating').fillna(0)
valid_movie_ids = set(user_item_jz.columns)
user_like = cosine_similarity(user_item_jz)

def tuijian_movies(user_id,top_n=5):
    like_user= np.argsort(user_like[user_id])[::1][1:11]
    rec={}
    for user in like_user:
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
print(tuijian_movies(2))
