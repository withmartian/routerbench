import pandas as pd

def update_elo(winner_elo, loser_elo, score_diff, k=32):
    """
    更新赢家和输家的ELO分数，考虑得分差异
    :param winner_elo: 赢家的当前ELO分数
    :param loser_elo: 输家的当前ELO分数
    :param score_diff: 赢家和输家之间的得分差异，范围为 0 到 1
    :param k: 调整ELO变化的系数
    :return: 新的赢家和输家ELO分数
    """
    expected_win = 1 / (1 + 10 ** ((loser_elo - winner_elo) / 400))
    new_winner_elo = winner_elo + k * (score_diff - expected_win)
    new_loser_elo = loser_elo - k * (score_diff - expected_win)
    return new_winner_elo, new_loser_elo

def apply_penalty(elo, penalty=1):
    """
    对所有模型施加较弱的惩罚
    :param elo: 当前ELO分数
    :param penalty: 惩罚的幅度，默认为5分
    :return: 应用惩罚后的ELO分数
    """
    return elo - penalty

def calculate_elo_scores(csv_file):
    # 读取CSV文件
    data = pd.read_csv(csv_file)

    # 初始化每个模型的ELO分数
    models = data.columns[1:-1]  # 假设第一列是prompt，最后一列是oracle_model_to_route_to
    elo_scores = {model: 1200 for model in models}

    # 遍历每个data entry
    for index, row in data.iterrows():
        winner_model = row['oracle_model_to_route_to']
        
        # 如果没有赢家，则跳过这条记录
        if winner_model == "no_model_correct" : continue

        winner_score = row[winner_model]
        
        for model in models:
            if model == winner_model:
                continue
            loser_score = row[model]

            # 计算得分差异 (确保在0到1之间)
            score_diff = max(0, min(1, winner_score - loser_score))
            
            winner_elo = elo_scores[winner_model]
            loser_elo = elo_scores[model]
            
            new_winner_elo, new_loser_elo = update_elo(winner_elo, loser_elo, score_diff)
            elo_scores[winner_model] = new_winner_elo
            elo_scores[model] = new_loser_elo

    # 对elo_scores字典进行降序排序
    sorted_elo_scores = dict(sorted(elo_scores.items(), key=lambda item: item[1], reverse=True))

    return sorted_elo_scores

# 使用示例
csv_file = '/Users/zhaozesen/Desktop/SchoolWork/SS24/router_by_spare_time/routerbench/output_filtered.csv'  # 替换为你的CSV文件路径
elo_scores = calculate_elo_scores(csv_file)
print(elo_scores)
