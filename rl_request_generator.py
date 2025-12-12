import datetime
import numpy as np
from random_generator import PassengerDemandGenerator

def generate_rl_requests_and_visualize(
    peak_rate, 
    base_rate=100, 
    seed=None, # 改为None以允许真正的随机性
    start_hour=7,
    duration_hours=2,
    output_csv_filename="rl_passenger_demands.csv",
    output_image_filename="rl_travel_requests_map.png",
    visualize=True, # 新增一个开关来控制可视化
    commute_direction='morning' # NEW: Enforce a specific commute pattern
):
    """
    为强化学习环境生成一组随机的乘客请求，并可选地将其可视化。

    Args:
        peak_rate (int): 高峰时段每小时的请求生成率。
        base_rate (int): 平峰时段每小时的请求生成率。
        seed (int, optional): 随机种子。默认为None，表示不设置种子。
        start_hour (int): 生成订单的开始小时 (0-23)。
        duration_hours (int): 生成订单的持续时长（小时）。
        output_csv_filename (str, optional): 保存生成的请求数据的CSV文件名。
        output_image_filename (str, optional): 保存可视化地图的图片文件名。
        visualize (bool): 是否生成并保存可视化图表。
        commute_direction (str): 'morning' (outskirts to central), 
                                 'evening' (central to outskirts), 
                                 or 'mixed' (time-based).
    Returns:
        list: 生成的乘客请求列表 (每个请求是一个字典)。
    """
    print(f"--- 开始为RL生成请求 (Peak Rate: {peak_rate}, Time: {start_hour}:00 for {duration_hours}h) ---")
    
    # 1. 初始化订单生成器
    generator = PassengerDemandGenerator(seed=seed)
    
    # 2. 定义生成时间范围
    start_date = datetime.datetime(2024, 1, 1, start_hour, 0, 0)
    end_date = start_date + datetime.timedelta(hours=duration_hours)
    
    # 3. NEW: Set the commute pattern based on the new parameter
    outskirts_pickup_ratio = None
    if commute_direction == 'morning':
        print("[Request Generator] Enforcing 'morning' commute: all requests from outskirts to central.")
        outskirts_pickup_ratio = 1.0
    elif commute_direction == 'evening':
        print("[Request Generator] Enforcing 'evening' commute: all requests from central to outskirts.")
        outskirts_pickup_ratio = 0.0
    else:
        print("[Request Generator] Using default time-based commute patterns.")

    # 4. 使用自定义的 peak_rate 生成订单
    print(f"正在生成订单，这可能需要一点时间...")
    demands = generator.generate_passenger_demands(
        start_date=start_date, 
        end_date=end_date,
        base_rate=base_rate,
        peak_rate=peak_rate, # 使用您自定义的高峰费率
        morning_peak_hour=8.5,
        evening_peak_hour=17.5,
        peak_width=2.0,
        outskirts_pickup_ratio=outskirts_pickup_ratio # Pass the override
    )
    
    print(f"总共生成了 {len(demands)} 个订单。")
    
    # 5. 将生成的订单保存到 CSV 文件
    if output_csv_filename:
        generator.save_demands_to_csv(demands, filename=output_csv_filename)
        
    # 6. 可视化订单的起点和终点 (仅在visualize为True时执行)
    if visualize:
        print("正在生成可视化图表...")
        generator.visualize_demands(demands)
        try:
            import os
            if os.path.exists('travel_requests_map.png'):
                os.rename('travel_requests_map.png', output_image_filename)
                print(f"可视化图表已保存到 '{output_image_filename}'")
        except Exception as e:
            print(f"重命名可视化文件时出错: {e}")
            print("图表可能已保存为 'travel_requests_map.png'")

    print("--- 订单生成完成 ---")
    return demands

if __name__ == '__main__':
    # --- 在这里设置您想要的参数 ---
    CUSTOM_PEAK_RATE = 500 # 例如，设置为500，您可以改成任何您想要的值
    
    # 调用主函数来生成订单并可视化
    generate_rl_requests_and_visualize(
        peak_rate=CUSTOM_PEAK_RATE,
        seed=42, # 直接运行时使用固定种子
        visualize=True, # 确保直接运行时总是可视化
        commute_direction='morning' # 确保所有请求都是从郊区到市中心
    ) 