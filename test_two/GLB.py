import numpy as np
import matplotlib.pyplot as plt

# 参数定义
num_clients = 100
omega = 0.5
alpha = 0.5
beta = 0.5
DS_max = 10  # 客户端选择延迟上限
DT_max = 10  # 训练延迟上限
DA = 10  # 算法状态聚合延迟
rrm = 10 ** -14
fm = 312.5
NmL = 1
Dml = NmL * 4000 / fm  # 使用固定的 Dml 来初始化，后面会根据 Sm 变化

A = omega * alpha
B = omega * beta * (DS_max + DT_max + DA)


def compute_theoretical_lower_bound_GLB(num_clients):
    # 定义ρ_min的变化范围
    rm_values = np.linspace(0.1, 1.0, num=10)

    # 初始化GLB_values数组
    GLB_values = np.zeros_like(rm_values)

    # 对每个ρ_min值计算GLB
    for i, rm in enumerate(rm_values):
        # 随机生成 Sm 数组，长度为客户端数量
        Sm_values = np.random.uniform(2000, 4000, size=num_clients)

        # 根据不同的 Sm 值计算 Emax 数组
        Emax_values = rrm * (Sm_values ** 3) / ((NmL * Sm_values / fm) ** 2)

        # 使用矢量化计算GLB
        sum_rho_cubed = num_clients * rm ** 3
        sum_rho_emax = num_clients * rm * (1 - rm) * Emax_values.mean()  # 使用平均值

        # 根据公式计算GLB
        GLB_values[i] = sum_rho_cubed - A * sum_rho_emax - B
        print(GLB_values)
    # 绘制GLB曲线
    plt.plot(rm_values, GLB_values, label='Theoretical Lower-bound GLB', marker='o')

    plt.xlabel('ρ_min')
    plt.ylabel('Computing Utility')
    plt.title('Theoretical Lower-bound GLB Curve')
    plt.legend()
    plt.grid(True)
    plt.xticks(rm_values)  # 确保x轴只显示我们定义的 rho_min 值
    plt.show()


def main():
    # 创建客户端
    num_clients = 100

    compute_theoretical_lower_bound_GLB(num_clients)


if __name__ == "__main__":
    main()