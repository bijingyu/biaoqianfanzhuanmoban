import json
import time
import websockets
import websockets.exceptions
import asyncio
import random
import matplotlib.pyplot as plt

import numpy as np
import src.config as cf
import toolFn as tf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

clients = []  # 使用列表存储客户端信息
current_client_number = 0
connected_clients = []  # 已连接客户端列表
federated_round = 1  # 当前联邦学习轮次
current_rho = 0  # 当前的ρ值
shutdown_event = asyncio.Event()  # 服务器关闭事件

aggregate_list = []
global_time = time.time()
train_steps = 0

shape1 = (500, cf.fl_config['max_federated_round'])  # 客户端数量 * 轮次
shape2 = (1, len(cf.fl_config['rho_list']))
shape3 = (len(cf.fl_config['rho_list']), cf.fl_config['max_federated_round'])  # rho数量 * 轮次
shape4 = (1, 500)

delay_train_vector = np.zeros(shape1)  # 训练延迟
delay_select_vector = np.zeros(shape1)  # 选择延迟
consumption_vector = np.zeros(shape1)  # 能耗

psi_j_vector = np.ones(shape1)  # 选择链路  默认1
psi_d_vector = np.ones(shape1)  # 传递延迟  默认1
psi_u_vector = np.ones(shape1)  # 上传链路  默认1
#  贪心算法
max_selected_clients = np.zeros(shape1)  # 选择的客户端
max_utility = np.zeros(shape2)  # 效用
max_rate_vector = np.zeros(shape3)  # 速率
max_avg_consumption = np.zeros(shape4)
# 贪心算法下限
glb_utility = np.zeros(shape2)  # 效用
#  正效用算法
guarantee_selected_clients = np.zeros(shape1)  # 选择的客户端
guarantee_utility = np.zeros(shape2)  # 效用
guarantee_rate_vector = np.zeros(shape3)  # 速率
guarantee_avg_consumption = np.zeros(shape4)


def init_vector():
    global shape1, shape4
    global delay_train_vector, delay_select_vector
    global consumption_vector, max_avg_consumption, guarantee_avg_consumption
    global max_selected_clients, guarantee_selected_clients
    global psi_j_vector, psi_d_vector, psi_u_vector

    shape1 = (500, cf.fl_config['max_federated_round'])  # 客户端数量 * 轮次
    shape4 = (1, 500)
    delay_train_vector = np.zeros(shape1)  # 训练延迟
    delay_select_vector = np.zeros(shape1)  # 选择延迟
    consumption_vector = np.zeros(shape1)  # 能耗
    psi_j_vector = np.ones(shape1)  # 选择链路  默认1
    psi_d_vector = np.ones(shape1)  # 传递延迟  默认1
    psi_u_vector = np.ones(shape1)  # 上传链路  默认1
    max_selected_clients = np.zeros(shape1)  # 选择的客户端
    guarantee_selected_clients = np.zeros(shape1)  # 选择的客户端
    max_avg_consumption = np.zeros(shape4)
    guarantee_avg_consumption = np.zeros(shape4)


#
def init_global_model():
    print('服务端模型初始化完成')


# 向所有满足条件的客户端发送全局模型
async def send_global_model():
    global federated_round, current_rho, global_time
    print("发送全局模型给所有 psi_j 为 1 的客户端")
    try:
        send_message = {
            'type': 'global_model',
        }
        target_index = np.where(psi_j_vector[:current_client_number * 50 + 49, federated_round - 1] == 1)[0]
        if target_index.size > 0:
            await asyncio.gather(
                *(clients[index]['ws'].send(json.dumps(send_message)) for index in target_index)
            )
        else:
            print("没有满足条件的客户端, 所有客户端选择链路断了， 进入下一轮")
            federated_round += 1
            if federated_round > cf.fl_config['max_federated_round']:
                federated_round = 1
                current_rho += 1
            await start_train()
        global_time = time.time()
        await asyncio.sleep(cf.delay_config['wait_delay_time'])
        print(
            f'客户端数量：{len(clients)}，'
            f'psi_j维度：{psi_j_vector.shape}， '
            f'psi_d维度：{psi_d_vector.shape}， '
            f'psi_u维度：{psi_u_vector.shape}，'
            f'选择延迟维度：{delay_select_vector.shape}，'
            f'训练延迟维度：{delay_train_vector.shape}，'
            f'能耗维度：{consumption_vector.shape}')
        rho = cf.fl_config['fix_rho']
        client_number = cf.fl_config['client_number'][current_client_number]
        print(f'开始Rho为{rho}的第{federated_round}次联邦学习，向{client_number}个客户端发送选择请求')
        await server_federated_learning_round()
    except websockets.exceptions.ConnectionClosedOK:
        print("WebSocket connection closed normally.")
    except Exception as e:
        print(f"An error occurred: {e}")


async def send_select(ws):
    select_msg = {
        'type': 'select',
        'data': 'select'
    }
    await ws.send(json.dumps(select_msg))


async def start_train():
    global global_time, federated_round, current_rho, train_steps
    if federated_round == 1:
        init_vector()
    target_client = clients[:current_client_number * 50 + 50]
    await asyncio.gather(*(send_select(client['ws']) for client in target_client))  # 同时发送连接请求
    train_steps = 1
    global_time = time.time()  # 记录发送时间
    await asyncio.sleep(cf.delay_config['selection_timeout'] + 0.5)  # 等待客户端响应时间
    await send_global_model()


def computed_delay(round_selected):
    # select_client = np.where(round_selected == 1)[0]

    # 提取索引数组
    psi_j = psi_j_vector[round_selected, :]
    psi_d = psi_u_vector[round_selected, :]
    psi_u = psi_u_vector[round_selected, :]
    round_select_delay = delay_select_vector[round_selected, :]  # 该轮选择时间
    round_train_delay = delay_train_vector[round_selected, :]  # 该轮训练时间
    select_delay = 0
    train_delay = 0

    if round_selected.size > 0:
        max_select_delay = np.max(round_select_delay * psi_j, axis=1)
        select_delay = np.minimum(max_select_delay, cf.delay_config['selection_timeout'])
        max_train_delay = np.max(psi_d * psi_u * round_train_delay, axis=1)
        train_delay = np.minimum(max_train_delay, cf.delay_config['train_timeout'])
    delay = (np.mean(select_delay) +
             np.mean(train_delay) +
             max(aggregate_list) +
             cf.delay_config['down_timeout'] +
             cf.delay_config['up_timeout'])
    return delay


def computed_rate(selected_clients):
    psi_u = psi_u_vector[selected_clients, federated_round - 1]
    psi_d = psi_d_vector[selected_clients, federated_round - 1]
    psi_u_where = np.where(psi_u == 1)[0]
    psi_d_where = np.where(psi_d == 1)[0]
    finish = np.intersect1d(psi_u_where, psi_d_where)
    # finish = np.where(psi_u == 1)[0]
    if selected_clients.size != 0:
        return (finish.size / selected_clients.size) * 100
    else:
        return 1000


#  计算效用
async def computed_utility():
    global federated_round, aggregate_list, current_client_number

    round_max_selected = np.where(max_selected_clients[:current_client_number * 50 + 50, federated_round - 1] == 1)[
        0]  # 该轮贪心算法选中, 一维
    round_guarantee_selected = \
        np.where(guarantee_selected_clients[:current_client_number * 50 + 50, federated_round - 1] == 1)[
            0]  # 该轮正效用算法选中, 一维
    max_rate_vector[current_client_number, federated_round - 1] = computed_rate(round_max_selected)  # 计算贪心完成率
    guarantee_rate_vector[current_client_number, federated_round - 1] = computed_rate(
        round_guarantee_selected)  # 计算正效用完成率

    # 同时每个客户端能耗
    for index in range(len(clients[:current_client_number * 50 + 50])):
        max_avg_consumption[0, index] += (consumption_vector[index, federated_round - 1] *
                                          max_selected_clients[index, federated_round - 1])
        guarantee_avg_consumption[0, index] += (consumption_vector[index, federated_round - 1] *
                                                guarantee_selected_clients[index, federated_round - 1])

    if federated_round == cf.fl_config['max_federated_round']:
        rho_double = (cf.fl_config['fix_rho'] * (1 - cf.fl_config['fix_rho']))
        a = cf.server_config['alpha'] * cf.server_config['omega']
        b = cf.server_config['beta'] * cf.server_config['omega']

        all_max_select = np.where(np.any(max_selected_clients == 1, axis=1))[0]
        all_guarantee_select = np.where(np.any(guarantee_selected_clients == 1, axis=1))[0]
        max_delay = computed_delay(all_max_select)
        max_consumption = np.mean(max_avg_consumption / cf.fl_config['max_federated_round'])

        max_utility[0, current_client_number] = (
                (cf.fl_config['fix_rho'] ** 3) * len(all_max_select) -
                a * rho_double * max_consumption * len(all_max_select) -
                b * max_delay)

        guarantee_delay = computed_delay(all_guarantee_select)
        guarantee_consumption = np.mean(guarantee_avg_consumption / cf.fl_config['max_federated_round'])

        guarantee_utility[0, current_client_number] = (
                cf.fl_config['fix_rho'] ** 3 * len(all_guarantee_select) -
                a * rho_double * guarantee_consumption * len(all_guarantee_select) -
                b * guarantee_delay)

        glb_local_delay = (cf.client_config['local_update_number'] * 4000) / cf.client_config['computing_capability']
        glb_train_delay = glb_local_delay + cf.delay_config['down_timeout'] + cf.delay_config['up_timeout']
        glb_delay = cf.delay_config['selection_timeout'] + glb_train_delay + max(aggregate_list)
        # glb_consumption = cf.client_config['power_factor'] * (4000 ** 3) / (glb_local_delay ** 2)
        glb_consumption = np.max(max_avg_consumption / cf.fl_config['max_federated_round'])
        glb_utility[0, current_client_number] = (
                    (cf.fl_config['fix_rho'] ** 3) * len(all_max_select) -
                    a * rho_double * glb_consumption * len(all_max_select) -
                    b * glb_delay)

        federated_round = 1
        current_client_number += 1
        aggregate_list = []
    federated_round += 1


async def server_federated_learning_round():
    global federated_round, current_rho, aggregate_list
    print(f'开始聚合全局模型')
    start_time = time.time()
    target_index = np.where(psi_u_vector[:current_client_number * 50 + 50, federated_round - 1] == 1)[0]

    if target_index.size != 0:
        print('联邦学习, 开始聚合客户端模型和梯度')
        aggregate_wait_time = random.uniform(0.1, 0.5)
        await asyncio.sleep(aggregate_wait_time)
        print('完成聚合')
    else:
        print('没有客户端需要聚合')

    end_time = time.time()
    delay_aggregate = end_time - start_time
    aggregate_list.append(delay_aggregate)  # 时间没轮次距离时间
    await computed_utility()

    if current_client_number == cf.fl_config['client_number'].size:
        print('rho 值已到达最大值，退出')

        print(f'贪心长期效用：{max_utility}')
        print(f'正保证长期效用：{guarantee_utility}')
        print(f'贪心下限长期效用， {glb_utility}')

        utility_y_info = [
            {'value': max_utility[0], 'label': '贪心算法', 'color': 'red'},
            {'value': guarantee_utility[0], 'label': '正保证算法', 'color': 'green'},
            {'value': glb_utility[0], 'label': '贪心下限', 'color': 'blue'}
        ]
        utility_title = f"多个客户端的效用曲线"
        tf.plot_line(cf.fl_config['client_number'], utility_y_info, x_label='client_number', y_label='G', title=utility_title)

        max_finish_rate = [np.mean(row[row != 1000]) if np.any(row != 1000) else 0 for row in max_rate_vector]
        guarantee_finish_rate = [np.mean(row[row != 1000]) if np.any(row != 1000) else 0 for row in
                                 guarantee_rate_vector]
        print(f'贪心完成率：{max_finish_rate}')
        print(f'正保证完成率：{guarantee_finish_rate}')
        rate_y_info = [
            {'value': max_finish_rate, 'label': '贪心完成率', 'color': 'red'},
            {'value': guarantee_finish_rate, 'label': '正保证完成率', 'color': 'green'}
        ]
        rate_title = f"多个客户端的完成率曲线"
        tf.plot_line(cf.fl_config['client_number'], rate_y_info, x_label='client_number', y_label='rate', title=rate_title)

        shutdown_event.set()  # 设置关闭事件
        return

    await start_train()


# 更新客户端列表内容
def update_client(key, target_value, new_data):
    for client in clients:
        if client.get(key) == target_value:
            client.update(new_data)


def psi_disconnected(index):
    if train_steps == 0:
        psi_j_vector[index, federated_round - 1] = 0
    elif train_steps == 1:
        psi_u_vector[index, federated_round - 1] = 0
    elif train_steps == 2:
        psi_u_vector[index, federated_round - 1] = 0


# 心跳检测
async def heartbeat_check(shutdown):
    global train_steps
    while not shutdown.is_set():
        await asyncio.sleep(cf.ws_config['heartbeat_interval'])
        # 找断开连接的用户
        disconnected_clients = []
        for client in clients:
            client_id = client.get('id')
            if not client_id:
                continue
            if time.time() - client['last_active'] > cf.ws_config['client_timeout']:
                disconnected_clients.append(client_id)
        # 不活动断开
        for client_id in disconnected_clients:
            print(f"客户端 {client_id} 已经断开连接.")
            index = tf.client_index('id', client_id, clients)
            psi_disconnected(index)
        # 发送新一轮心跳，检测客户端主动断开
        for client in clients:
            try:
                await client['ws'].send(json.dumps({'type': 'heartbeat'}))
            except websockets.exceptions.ConnectionClosed:
                print(f"客户端 {client['id']} 已经断开连接.")
                index = tf.client_index('id', client['id'], clients)
                psi_disconnected(index)


def positive_guarantee(ws):
    index = tf.client_index('ws', ws, clients)
    avg_consumption_guarantee = 0
    avg_train_delay_guarantee = 0

    if federated_round != 1:
        avg_train_delay_guarantee = np.mean(delay_train_vector[index, :federated_round - 1])
        avg_consumption_guarantee = np.mean(consumption_vector[index, :federated_round - 1])

    guarantee = cf.fl_config['fix_rho'] ** 2 - cf.server_config['omega'] * (
            cf.server_config['alpha'] * (1 - cf.fl_config['fix_rho']) * avg_consumption_guarantee +
            cf.server_config['beta'] * avg_train_delay_guarantee)
    return guarantee


# websocket处理函数
async def server_handler(ws):
    print('有客户端连接, 对该用户初始化')
    connected_clients.append(ws)
    client_id = tf.generate_client_id()
    clients.append({
        'ws': ws,  # websocket连接对象
        'id': client_id,  # 客户端唯一标识符ID
        'last_active': time.time(),  # 上次活跃时间
    })
    print(f"客户端 {client_id} 连接成功")
    try:
        async for message in ws:
            msg = json.loads(message)
            index = tf.client_index('id', client_id, clients)  # 该客户端索引

            # current_rho_value = cf.fl_config['rho_list'][current_rho]
            # delay_local_train_timeout = (cf.delay_config['train_timeout'] -
            #                              cf.delay_config['down_timeout'] -
            #                              cf.delay_config['up_timeout'])
            if msg['type'] == 'select':
                connect_rate = random.uniform(0, 1)  # 随机连接概率
                update_client('id', client_id, {'last_active': time.time(), })

                # 贪心算法选择链路为1则选择，正效用算法选择链路为1且预测效用大于0则选择
                guarantee = positive_guarantee(ws)
                # current_rho_value = cf.fl_config['rho_list'][current_rho]
                if connect_rate <= cf.fl_config['fix_rho']:
                    psi_j_vector[index, federated_round - 1] = 1
                    max_selected_clients[index, federated_round - 1] = 1
                    if guarantee > 0:
                        guarantee_selected_clients[index, federated_round - 1] = 1
                else:
                    psi_j_vector[index, federated_round - 1] = 0

                delay_select_vector[index, federated_round - 1] = time.time() - global_time

                print(
                    f"收到来自客户端 {client_id} 的选择请求,"
                    f"connect_rate: {connect_rate}, "
                    f"psi_j: {psi_j_vector[index, federated_round - 1]} "
                    f"预期效用: {guarantee}, "
                    f"选择延时：{delay_select_vector[index, federated_round - 1]}")

            elif msg['type'] == 'local_train':
                # print(f'收到来自客户端的本地模型参数和梯度, 开始进入聚合轮次')
                update_client('id', client_id, {'last_active': time.time(), })

                connect_rate = random.uniform(0, 1)  # 随机连接概率
                # 传递链路断了， 则上传链路也断
                psi_d_vector[index, federated_round - 1] = msg['data']['psi_d']
                delay_train_vector[index, federated_round - 1] = msg['data']['delay_local']
                # current_rho_value = cf.fl_config['rho_list'][current_rho]

                if connect_rate > cf.fl_config['fix_rho']:  # 上行断
                    psi_u_vector[index, federated_round - 1] = 0
                    consumption_vector[index, federated_round - 1] = msg['data']['energy_consumption']
                else:
                    psi_u_vector[index, federated_round - 1] = 1
                    consumption_vector[index, federated_round - 1] = 0

                print(
                    f"客户端 {client_id} 训练结束,psi_d: {psi_d_vector[index, federated_round - 1]}, "
                    f"connect_rate: {connect_rate}"
                    f"current_rho: {current_rho}"
                    f"psi_u: {psi_u_vector[index, federated_round - 1]},  "
                    f"训练延时: {delay_train_vector[index, federated_round - 1]}, "
                    f"消耗: {consumption_vector[index, federated_round - 1]}")

            elif msg['type'] == 'heartbeat':
                update_client('id', client_id, {'last_active': time.time()})
    except websockets.exceptions.ConnectionClosed:
        print(f"客户端 {client_id} 已经断开连接.")
        index = tf.client_index('id', client_id, clients)
        psi_disconnected(index)
    except Exception as e:
        print(f"处理客户端消息时发生错误: {e}")
        index = tf.client_index('id', client_id, clients)
        psi_disconnected(index)


async def main():
    init_global_model()
    start_server = websockets.serve(server_handler, cf.ws_config['server_ip'], cf.ws_config['server_port'])
    server = await start_server
    wait_time = cf.fl_config['first_wait_time']
    print(
        f"服务器启动在 {cf.ws_config['server_ip']}:{cf.ws_config['server_port']}, 并在{wait_time}秒后启动第一轮联邦学习.")
    await asyncio.sleep(wait_time)
    print("时间到, 对向量初始化,启动第一轮联邦学习")
    await asyncio.create_task(start_train())
    await asyncio.create_task(heartbeat_check(shutdown_event))  # 启动心跳检测任务
    await shutdown_event.wait()  # 等待关闭事件
    server.close()  # 关闭服务器
    await server.wait_closed()
    tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]  # 取消所有任务
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('服务器手动关闭')
