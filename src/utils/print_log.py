def log_result(result, role):
    print(f"{role}模型测试结果 | "
          f"准确率：{result[0]:.4f} | "
          f"精确率：{result[1]:.4f} | "
          f"召回率: {result[2]:.4f} | "
          f"F1：{result[3]:.4f} |  "
          f"MCC:{result[4]:.4f} | ")