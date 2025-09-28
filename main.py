from operator import index

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, request, jsonify, render_template_string

# 创建Flask应用
app = Flask(__name__)

# 全局加载电影数据
movies = pd.read_csv('ml-32m/movies.csv')
print(f"电影数据加载完成: {len(movies)} 部电影")

# 全局加载评分数据（限制数据量以便运行）
ratings = pd.read_csv('ml-32m/ratings.csv')
print(f"评分数据加载完成: {len(ratings)} 条评分")

# 构建用户和物品的映射，减少索引范围
unique_users = ratings['userId'].unique()
unique_movies = ratings['movieId'].unique()

# 创建映射字典
user_to_index = {user: idx for idx, user in enumerate(unique_users)}
movie_to_index = {movie: idx for idx, movie in enumerate(unique_movies)}
index_to_movie = {idx: movie for movie, idx in movie_to_index.items()}
index_to_user = {idx: user for user, idx in user_to_index.items()}

# 转换为稀疏矩阵的坐标格式
data = ratings['rating'].values
row = ratings['userId'].map(user_to_index).values
col = ratings['movieId'].map(movie_to_index).values

# 创建用户-物品稀疏矩阵（CSR格式）
user_item_sparse = csr_matrix((data, (row, col)), shape=(len(unique_users), len(unique_movies)))
print(f"用户-物品稀疏矩阵创建完成: {user_item_sparse.shape[0]} 个用户, {user_item_sparse.shape[1]} 部电影")
print(f"稀疏矩阵密度: {(user_item_sparse.nnz / (user_item_sparse.shape[0] * user_item_sparse.shape[1])):.6f}")

# 为了基于物品的推荐，我们需要物品-用户矩阵（转置）
item_user_sparse = user_item_sparse.T
print(f"物品-用户稀疏矩阵创建完成")

# 预计算用户相似度（只计算小样本用于演示，实际应用中可以按需计算）
SAMPLE_USERS = min(5000, len(unique_users))  # 只取前5000个用户进行相似度计算
print(f"计算用户相似度（样本大小: {SAMPLE_USERS}）...")
user_subset = user_item_sparse[:SAMPLE_USERS]
user_like = cosine_similarity(user_subset)
print("用户相似度计算完成")

# 预计算物品相似度（只计算热门电影）
# 先找出评分次数最多的电影
movie_popularity = np.array(user_item_sparse.sum(axis=0)).flatten()
top_movie_indices = np.argsort(movie_popularity)[::-1][:3000]  # 取评分最多的前3000部电影
item_subset = item_user_sparse[top_movie_indices]
print(f"计算物品相似度（热门电影数量: {len(top_movie_indices)}）...")
item_like = cosine_similarity(item_subset)
print("物品相似度计算完成")

# 创建物品相似度的映射
top_movie_ids = [index_to_movie[idx] for idx in top_movie_indices]
item_to_subset_idx = {movie_id: idx for idx, movie_id in enumerate(top_movie_ids)}

# 基于用户的推荐函数
def tuijian_user_item(user_id, top_n=5):
    # 检查用户ID是否有效
    if user_id not in user_to_index:
        return []
    
    user_idx = user_to_index[user_id]
    
    # 如果用户在我们预计算的样本范围内
    if user_idx < SAMPLE_USERS:
        # 找到最相似的10个用户（排除自己）
        like_user_idx = np.argsort(user_like[user_idx])[::-1][1:11]
        like_user_original_ids = [index_to_user[idx] for idx in like_user_idx]
    else:
        # 对于超出样本范围的用户，我们临时计算相似度
        # 提取这个用户的评分向量
        user_vector = user_item_sparse[user_idx]
        # 与样本用户计算相似度
        similarities = cosine_similarity(user_vector, user_subset)[0]
        # 找到最相似的10个用户
        like_user_idx = np.argsort(similarities)[::-1][:10]
        like_user_original_ids = [index_to_user[idx] for idx in like_user_idx]
    
    # 收集相似用户喜欢的电影
    rec = {}
    for similar_user_id in like_user_original_ids:
        similar_user_idx = user_to_index[similar_user_id]
        # 找出这个用户评分较高(>4.0)的电影
        user_ratings = user_item_sparse[similar_user_idx]
        high_rated_indices = user_ratings.nonzero()[1][user_ratings.data > 4.0]
        
        for movie_idx in high_rated_indices:
            movie_id = index_to_movie[movie_idx]
            # 检查目标用户是否看过这个电影
            if user_item_sparse[user_idx, movie_idx] == 0:
                rec[movie_id] = rec.get(movie_id, 0) + 1
    
    # 按推荐计数排序并返回前N个
    sorted_rec = sorted(rec.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return sorted_rec

# 基于物品的推荐函数
def tuijian_item_item(user_id, top_n=5):
    # 检查用户ID是否有效
    if user_id not in user_to_index:
        return []
    
    user_idx = user_to_index[user_id]
    # 获取用户评分向量
    user_ratings = user_item_sparse[user_idx]
    # 获取用户评分较高(>4.0)的电影索引
    high_rated_indices = user_ratings.nonzero()[1][user_ratings.data > 4.0]
    high_rated_movie_ids = [index_to_movie[idx] for idx in high_rated_indices]
    
    # 统计推荐分数
    rec = {}
    for movie_id in high_rated_movie_ids:
        # 检查电影是否在我们预计算的热门电影中
        if movie_id in item_to_subset_idx:
            subset_idx = item_to_subset_idx[movie_id]
            # 找到与当前电影最相似的10个电影
            similar_items = np.argsort(item_like[subset_idx])[::-1][1:11]
            
            # 累加相似度分数
            for sim_idx in similar_items:
                sim_movie_id = top_movie_ids[sim_idx]
                sim_movie_idx = movie_to_index[sim_movie_id]
                
                # 检查用户是否已看过这个电影
                if user_item_sparse[user_idx, sim_movie_idx] == 0:
                    rec[sim_movie_id] = rec.get(sim_movie_id, 0) + item_like[subset_idx, sim_idx]
    
    # 按推荐分数排序并返回前N个
    sorted_rec = sorted(rec.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return sorted_rec

# 获取电影标题
def get_movie_title(movie_id):
    movie = movies[movies['movieId'] == movie_id]
    if len(movie) > 0:
        return movie['title'].values[0]
    return f"Movie {movie_id}"

# 主页面路由
@app.route('/')
def home():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>电影推荐系统</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {
                background-color: #f8f9fa;
                font-family: 'Microsoft YaHei', Arial, sans-serif;
            }
            .container {
                max-width: 800px;
                margin-top: 50px;
            }
            .card {
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            }
            .form-control {
                border-radius: 20px;
            }
            .btn-primary {
                border-radius: 20px;
                background-color: #007bff;
                border: none;
                padding: 8px 25px;
            }
            .btn-primary:hover {
                background-color: #0056b3;
            }
            .recommendation-card {
                margin-bottom: 15px;
                transition: transform 0.3s;
            }
            .recommendation-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 6px 12px rgba(0,0,0,0.15);
            }
            .result-section {
                margin-top: 30px;
            }
            .alert {
                border-radius: 20px;
            }
            .system-info {
                margin-top: 20px;
                background-color: #e7f3ff;
                padding: 15px;
                border-radius: 10px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="card">
                <div class="card-header text-center bg-primary text-white">
                    <h1>电影推荐系统</h1>
                </div>
                <div class="card-body">
                    <form id="recommendation-form" class="row g-3 align-items-center">
                        <div class="col-md-8">
                            <div class="input-group">
                                <span class="input-group-text">用户ID</span>
                                <input type="number" id="user-id" class="form-control" min="1" placeholder="请输入用户ID">
                            </div>
                        </div>
                        <div class="col-md-4">
                            <button type="submit" class="btn btn-primary w-100">获取推荐</button>
                        </div>
                    </form>
                    
                    <div class="system-info">
                        <h5>系统信息</h5>
                        <p>本系统基于MovieLens 32M数据集，使用协同过滤算法和稀疏矩阵优化为用户推荐电影。</p>
                        <p>已使用稀疏矩阵优化内存使用和计算效率，处理大规模数据集。</p>
                    </div>
                </div>
            </div>
            
            <div class="result-section">
                <div id="loading" class="alert alert-info d-none">
                    <strong>处理中...</strong> 正在为您生成个性化推荐，请稍候
                </div>
                
                <div id="user-based-results" class="d-none">
                    <h3 class="text-primary">基于用户的推荐</h3>
                    <div id="user-based-list"></div>
                </div>
                
                <div id="item-based-results" class="d-none">
                    <h3 class="text-primary">基于物品的推荐</h3>
                    <div id="item-based-list"></div>
                </div>
                
                <div id="error" class="alert alert-danger d-none"></div>
            </div>
        </div>
        
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
        <script>
            document.getElementById('recommendation-form').addEventListener('submit', function(e) {
                e.preventDefault();
                
                const userId = document.getElementById('user-id').value;
                
                // 清除之前的结果
                document.getElementById('user-based-results').classList.add('d-none');
                document.getElementById('item-based-results').classList.add('d-none');
                document.getElementById('error').classList.add('d-none');
                document.getElementById('loading').classList.remove('d-none');
                
                // 验证输入
                if (!userId || userId < 1) {
                    document.getElementById('loading').classList.add('d-none');
                    document.getElementById('error').textContent = '请输入有效的用户ID';
                    document.getElementById('error').classList.remove('d-none');
                    return;
                }
                
                // 获取基于用户的推荐
                fetch(`/recommend/user/${userId}`)
                    .then(response => response.json())
                    .then(userData => {
                        // 获取基于物品的推荐
                        return fetch(`/recommend/item/${userId}`)
                            .then(response => response.json())
                            .then(itemData => ({
                                userRecommendations: userData,
                                itemRecommendations: itemData
                            }));
                    })
                    .then(data => {
                        document.getElementById('loading').classList.add('d-none');
                        
                        // 检查是否有错误
                        if (data.userRecommendations.error || data.itemRecommendations.error) {
                            const errorMsg = data.userRecommendations.error || data.itemRecommendations.error || '获取推荐失败';
                            document.getElementById('error').textContent = errorMsg;
                            document.getElementById('error').classList.remove('d-none');
                            return;
                        }
                        
                        // 显示基于用户的推荐
                        if (data.userRecommendations.length > 0) {
                            const userList = document.getElementById('user-based-list');
                            userList.innerHTML = '';
                            data.userRecommendations.forEach(movie => {
                                const card = document.createElement('div');
                                card.className = 'card recommendation-card';
                                card.innerHTML = `
                                    <div class="card-body">
                                        <h5 class="card-title">${movie.title}</h5>
                                        <p class="card-text">推荐分数: ${movie.score}</p>
                                    </div>
                                `;
                                userList.appendChild(card);
                            });
                            document.getElementById('user-based-results').classList.remove('d-none');
                        }
                        
                        // 显示基于物品的推荐
                        if (data.itemRecommendations.length > 0) {
                            const itemList = document.getElementById('item-based-list');
                            itemList.innerHTML = '';
                            data.itemRecommendations.forEach(movie => {
                                const card = document.createElement('div');
                                card.className = 'card recommendation-card';
                                card.innerHTML = `
                                    <div class="card-body">
                                        <h5 class="card-title">${movie.title}</h5>
                                        <p class="card-text">推荐分数: ${movie.score.toFixed(2)}</p>
                                    </div>
                                `;
                                itemList.appendChild(card);
                            });
                            document.getElementById('item-based-results').classList.remove('d-none');
                        }
                    })
                    .catch(error => {
                        console.error('Error:', error);
                        document.getElementById('loading').classList.add('d-none');
                        document.getElementById('error').textContent = '获取推荐时出错，请重试';
                        document.getElementById('error').classList.remove('d-none');
                    });
            });
        </script>
    </body>
    </html>
    ''')

# API路由：基于用户的推荐
@app.route('/recommend/user/<int:user_id>', methods=['GET'])
def recommend_user_based(user_id):
    try:
        recommendations = tuijian_user_item(user_id)
        # 转换为包含电影名称的列表，并确保类型可JSON序列化
        result = [{
            'id': int(movie_id),  # 转换为Python int
            'title': get_movie_title(movie_id),
            'score': int(score)  # 转换为Python int
        } for movie_id, score in recommendations]
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API路由：基于物品的推荐
@app.route('/recommend/item/<int:user_id>', methods=['GET'])
def recommend_item_based(user_id):
    try:
        recommendations = tuijian_item_item(user_id)
        # 转换为包含电影名称的列表，并确保类型可JSON序列化
        result = [{
            'id': int(movie_id),  # 转换为Python int
            'title': get_movie_title(movie_id),
            'score': float(score)  # 转换为Python float
        } for movie_id, score in recommendations]
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# API路由：获取用户历史评分
@app.route('/user/<int:user_id>/ratings', methods=['GET'])
def get_user_ratings(user_id):
    try:
        if user_id not in user_to_index:
            return jsonify([])
            
        user_idx = user_to_index[user_id]
        user_ratings = user_item_sparse[user_idx]
        
        result = []
        for idx, movie_idx in enumerate(user_ratings.indices):
            movie_id = index_to_movie[movie_idx]
            rating = user_ratings.data[idx]
            # 从原始数据中获取timestamp
            timestamp_row = ratings[(ratings['userId'] == user_id) & (ratings['movieId'] == movie_id)]
            timestamp = timestamp_row['timestamp'].values[0] if not timestamp_row.empty else 0
            
            result.append({
                'movie_id': int(movie_id),  # 转换为Python int
                'title': get_movie_title(movie_id),
                'rating': float(rating),  # 转换为Python float
                'timestamp': int(timestamp)  # 转换为Python int
            })
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # 打印一些系统信息，帮助用户了解可用的用户ID范围
    min_user_id = ratings['userId'].min()
    max_user_id = ratings['userId'].max()
    print(f"系统准备就绪! 可用的用户ID范围: {min_user_id} - {max_user_id}")
    print(f"您可以在浏览器中访问 http://localhost:5000 来使用推荐系统")
    
    # 启动Flask应用
    app.run(debug=True, host='0.0.0.0', port=5000)



